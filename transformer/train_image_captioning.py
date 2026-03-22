import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from image_captioning_dataset import ImageCaptioningDataset, load_flickr8k_data, get_caption_tokenizer
from model import get_image_captioning_model
from config_image_captioning import get_weights_file_path, get_latest_weights, get_config

import warnings

from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime

import random
SEED = get_config()["seed"]
torch.manual_seed(SEED)
random.seed(SEED)

def get_dataset(config):

    from model import ImageEncoder

    train_raw, validation_raw, test_raw = load_flickr8k_data(config)

    caption_tokenizer = get_caption_tokenizer(config, train_raw, force_rewrite=True)

    image_encoder = ImageEncoder(config['model_dimension'], pretrained=config.get('image_encoder_pretrained', True))

    image_encoder.eval()

    training_dataset = ImageCaptioningDataset(
        train_raw, 
        image_encoder, 
        caption_tokenizer, 
        config['context_size'],
        image_size=config.get('image_size', 224)
    )
    validation_dataset = ImageCaptioningDataset(
        validation_raw, 
        image_encoder, 
        caption_tokenizer, 
        config['context_size'],
        image_size=config.get('image_size', 224)
    )
    test_dataset = ImageCaptioningDataset(
        test_raw, 
        image_encoder, 
        caption_tokenizer, 
        config['context_size'],
        image_size=config.get('image_size', 224)
    )

    training_dataloader = DataLoader(training_dataset, batch_size=config['batch_size'], shuffle=True)
    validation_dataloader = DataLoader(validation_dataset, batch_size=config['batch_size'], shuffle=False)

    return training_dataloader, validation_dataloader, caption_tokenizer, image_encoder

def run_validation(model, validation_dataloader, caption_tokenizer, context_size, device, loss_function):
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(validation_dataloader, desc="Validating"):
            images = batch['image'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)
            label = batch['label'].to(device)

            encoder_output = model.encode(images)
            decoder_output = model.decode(encoder_output, None, decoder_input, decoder_mask)
            transformer_output = model.project(decoder_output)

            loss = loss_function(transformer_output.view(-1, caption_tokenizer.get_vocab_size()), label.view(-1))
            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    print(f"Validation Loss: {avg_loss:.4f}")
    return avg_loss

def train_model(config):

    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'Using GPU: {torch.cuda.get_device_name(0)}')
        print(f'  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        print(f'Using Apple Silicon GPU (MPS)')
    else:
        device = torch.device('cpu')
        print(f'Using CPU (GPU not available - trening će biti sporiji)')
        print(f'  For faster training, use a machine with CUDA GPU')

    if config.get('force_gpu', False):
        gpu_available = torch.cuda.is_available() or (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())
        if not gpu_available:
            raise RuntimeError("GPU is required but not available. Set 'force_gpu: False' in config to use CPU.")

    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)

    training_dataloader, validation_dataloader, caption_tokenizer, image_encoder = get_dataset(config)

    model = get_image_captioning_model(config, caption_tokenizer.get_vocab_size()).to(device)

    writer = SummaryWriter(config['experiment_name'])

    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], eps=1e-9)

    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        print(f'  CuDNN benchmarking: Enabled (faster training)')

    initial_epoch = 0
    global_step = 0
    preload = config['preload']
    model_filename = get_latest_weights(config) if preload == 'latest' else get_weights_file_path(config, preload) if preload else None

    if model_filename and Path(model_filename).exists():
        print(f"Preloading model {model_filename}.")
        state = torch.load(model_filename)
        optimizer.load_state_dict(state['optimizer_state_dict'])
        model.load_state_dict(state['model_state_dict'])
        initial_epoch = state['epoch'] + 1
        global_step = state['global_step']
    else:
        print("No model to preload, starting from the beginning.")

    loss_function = nn.CrossEntropyLoss(
        ignore_index=caption_tokenizer.token_to_id('[PAD]'), 
        label_smoothing=0.1
    ).to(device)

    metrics_file = Path(config.get('metrics_file', 'training_metrics.json'))
    training_metrics = []

    if model_filename and Path(model_filename).exists() and metrics_file.exists():
        try:
            with open(metrics_file, 'r') as f:
                training_metrics = json.load(f)
            print(f"Loaded existing metrics from {metrics_file} ({len(training_metrics)} epochs)")
        except Exception as e:
            print(f"Could not load existing metrics: {e}, starting fresh")
            training_metrics = []

    for epoch in range(initial_epoch, config['num_epochs']):

        epoch_train_losses = []

        batch_iterator = tqdm(training_dataloader, desc=f"Processing epoch {epoch:02d}")
        for batch in batch_iterator:

            model.train()

            image_encoder.train()

            images = batch['image'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)
            label = batch['label'].to(device)

            encoder_output = model.encode(images)
            decoder_output = model.decode(encoder_output, None, decoder_input, decoder_mask)
            transformer_output = model.project(decoder_output)

            loss = loss_function(
                transformer_output.view(-1, caption_tokenizer.get_vocab_size()), 
                label.view(-1)
            )
            epoch_train_losses.append(loss.item())
            batch_iterator.set_postfix({"loss": f"{loss.item():6.3f}"})

            writer.add_scalar('train_loss', loss.item(), global_step)
            writer.flush()

            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

            global_step += 1

        avg_train_loss = sum(epoch_train_losses) / len(epoch_train_losses) if epoch_train_losses else 0.0

        val_loss = run_validation(model, validation_dataloader, caption_tokenizer, config['context_size'], device, loss_function)

        epoch_metrics = {
            'epoch': epoch,
            'train_loss': avg_train_loss,
            'validation_loss': val_loss,
            'timestamp': datetime.now().isoformat(),
            'global_step': global_step
        }
        training_metrics.append(epoch_metrics)

        with open(metrics_file, 'w') as f:
            json.dump(training_metrics, f, indent=2)
        print(f"Metrics saved to {metrics_file}")

        model_filename = get_weights_file_path(config, f'{epoch:02d}')
        if epoch % 10 == 9 or epoch == 0 or epoch == config['num_epochs'] - 1:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'global_step': global_step
            }, model_filename)
            print(f"Model saved to {model_filename}")

    final_model_filename = get_weights_file_path(config, 'final')
    torch.save({
        'epoch': config['num_epochs'] - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'global_step': global_step,
        'config': config
    }, final_model_filename)
    print(f"\nFinal model saved to {final_model_filename}")

    final_metrics_summary = {
        'total_epochs': config['num_epochs'],
        'final_train_loss': training_metrics[-1]['train_loss'] if training_metrics else None,
        'final_validation_loss': training_metrics[-1]['validation_loss'] if training_metrics else None,
        'best_train_loss': min([m['train_loss'] for m in training_metrics]) if training_metrics else None,
        'best_validation_loss': min([m['validation_loss'] for m in training_metrics]) if training_metrics else None,
        'training_completed_at': datetime.now().isoformat(),
        'device': str(device),
        'config': config
    }

    with open(metrics_file, 'r') as f:
        all_metrics = json.load(f)

    all_metrics.append({
        'summary': final_metrics_summary
    })

    with open(metrics_file, 'w') as f:
        json.dump(all_metrics, f, indent=2)



if __name__ == "__main__":
    warnings.filterwarnings('ignore')
    config = get_config()
    train_model(config)