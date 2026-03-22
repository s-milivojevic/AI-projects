from pathlib import Path
from typing import Dict, Any

def get_config():
    return {
        "batch_size": 32,
        "num_epochs": 25,
        "learning_rate": 3 * 10**-4,
        "context_size": 64,
        "model_dimension": 128,
        "target_language": "caption",
        "model_folder": "weights",
        "model_basename": "image_captioning_",
        "preload": None,
        "tokenizer_file": "tokenizer_{0}.json",
        "experiment_name": "runs/image_captioning",
        "seed": 561,
        "number_of_blocks": 3,
        "heads": 8,
        "dropout": 0.1,
        "feed_forward_dimension": 512,
        "image_size": 224,
        "image_encoder_pretrained": True,

        "force_gpu": True,

        "flickr30k_folder": "flickr30k",
        "max_train_samples": None,
        "max_val_samples": None,
        "max_test_samples": None,

        "metrics_file": "training_metrics.json",
    }

def get_weights_file_path(
        config, 
        epoch: str
    ) -> str:
    model_folder = config['model_folder']
    model_basename = config['model_basename']
    model_filename = f"{model_basename}{epoch}.pt"

    return str(Path('.') / model_folder / model_filename)

def get_latest_weights(config) -> str:
    model_folder = config['model_folder']
    model_basename = config['model_basename']
    model_filename = f"{model_basename}*"
    model_filenames = list(Path(model_folder).glob(model_filename))

    if len(model_filenames) == 0:
        return None

    def extract_epoch(filename):
        epoch_str = filename.stem.split('_')[-1]
        try:
            return int(epoch_str)
        except ValueError:
            return -1

    model_filenames.sort(key = extract_epoch)

    for model_file in reversed(model_filenames):
        epoch_str = model_file.stem.split('_')[-1]
        try:
            int(epoch_str)
            return str(model_file)
        except ValueError:
            continue

    if model_filenames:
        return str(model_filenames[-1])

    return None