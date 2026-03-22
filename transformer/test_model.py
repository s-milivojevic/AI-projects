import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
from pathlib import Path
import json
import csv
import random
from datetime import datetime
from model import get_image_captioning_model
from config_image_captioning import get_config, get_latest_weights, get_weights_file_path
from tokenizers import Tokenizer

def causal_mask(size: int) -> torch.Tensor:
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0

def generate_caption(model, image, tokenizer, device, context_size=64, max_length=None):
    if max_length is None:
        max_length = context_size

    model.eval()
    with torch.no_grad():
        encoder_output = model.encode(image.to(device))

        sos_token = tokenizer.token_to_id('[SOS]')
        eos_token = tokenizer.token_to_id('[EOS]')

        decoder_input = torch.tensor([[sos_token]], dtype=torch.long).to(device)
        caption_ids = []

        for _ in range(max_length):
            decoder_mask = causal_mask(decoder_input.size(1)).type(torch.int).to(device)

            decoder_output = model.decode(encoder_output, None, decoder_input, decoder_mask)
            probs = model.project(decoder_output[:, -1, :])
            next_token = torch.argmax(probs, dim=-1).item()

            if next_token == eos_token:
                break

            caption_ids.append(next_token)
            decoder_input = torch.cat([
                decoder_input,
                torch.tensor([[next_token]], dtype=torch.long).to(device)
            ], dim=1)

        caption = tokenizer.decode(caption_ids)

    return caption

def load_test_images_direct(flickr30k_folder, num_images=10):
    flickr30k_path = Path(flickr30k_folder)

    if not flickr30k_path.exists():
        raise ValueError(f"Flickr30k folder ne postoji: {flickr30k_path}")

    images_folder = None
    for folder_name in ["flickr30k_images", "Images", "images"]:
        potential_folder = flickr30k_path / folder_name
        if potential_folder.exists():
            images_folder = potential_folder
            break

    if images_folder is None:
        raise ValueError(f"Images folder nije pronađen u {flickr30k_path}")

    captions_file = None
    for file_name in ["captions.txt", "results.csv", "results.txt", "token.txt"]:
        potential_file = flickr30k_path / file_name
        if potential_file.exists():
            captions_file = potential_file
            break

    if captions_file is None:
        raise ValueError(f"Captions file nije pronađen u {flickr30k_path}")

    image_captions = {}

    if captions_file.suffix == '.csv' or captions_file.name == 'captions.txt':
        with open(captions_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
                is_simple_format = len(header) == 2 and 'image' in header[0].lower() and 'caption' in header[1].lower()
            except:
                is_simple_format = False
                f.seek(0)
                reader = csv.reader(f)

            for row in reader:
                if is_simple_format or captions_file.name == 'captions.txt':
                    if len(row) >= 2:
                        img_name = row[0].strip()
                        caption = ','.join(row[1:]).strip()
                        img_id = Path(img_name).stem
                        if img_id not in image_captions:
                            image_captions[img_id] = []
                        image_captions[img_id].append(caption)
                elif len(row) >= 3:
                    img_id, cap_num, caption = row[0], row[1], row[2]
                    if img_id not in image_captions:
                        image_captions[img_id] = []
                    image_captions[img_id].append(caption.strip())
    else:
        with open(captions_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split('\t', 1)
                    if len(parts) == 2:
                        img_id = parts[0]
                        caption = parts[1].split('\t', 1)
                        if len(caption) == 2:
                            cap_num, caption_text = caption
                            if img_id not in image_captions:
                                image_captions[img_id] = []
                            image_captions[img_id].append(caption_text.strip())

    image_files = list(images_folder.glob("*.jpg")) + list(images_folder.glob("*.png"))

    valid_images = []
    for img_file in image_files:
        img_id = img_file.stem
        if img_id in image_captions and len(image_captions[img_id]) > 0:
            valid_images.append((img_file, img_id, image_captions[img_id][0]))

    random.seed(42)
    random.shuffle(valid_images)
    selected_images = valid_images[:num_images]

    images_data = []
    for idx, (img_file, img_id, caption) in enumerate(selected_images):
        try:
            pil_image = Image.open(img_file).convert('RGB')
            images_data.append({
                'index': idx,
                'image': pil_image,
                'ground_truth': caption,
                'image_path': str(img_file),
                'image_id': img_id
            })
        except Exception as e:
            print(f"Error loading image {img_file}: {e}")
            continue

    return images_data

def main():
    import random

    config = get_config()

    SEED = config.get('seed', 42)
    torch.manual_seed(SEED)
    random.seed(SEED)

    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'Using GPU: {torch.cuda.get_device_name(0)}')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        print(f'Using Apple Silicon GPU (MPS)')
    else:
        device = torch.device('cpu')
        print(f'Using CPU')

    print("\n" + "="*70)
    print("TESTIRANJE OBUČENOG MODELA")
    print("="*70 + "\n")

    print("Učitavanje tokenizer-a...")
    tokenizer_path = Path(config['tokenizer_file'].format('caption'))
    if not tokenizer_path.exists():
        raise ValueError(f"Tokenizer fajl ne postoji: {tokenizer_path}. Tokenizer mora biti kreiran pre testiranja.")

    caption_tokenizer = Tokenizer.from_file(str(tokenizer_path))
    print(f"Tokenizer ucitan iz {tokenizer_path}")
    print(f"  Vocabulary size: {caption_tokenizer.get_vocab_size()}")

    print("Učitavanje obučenog modela...")
    model_path = get_weights_file_path(config, 'final')

    if not Path(model_path).exists():
        model_path = get_latest_weights(config)
        if model_path is None or not Path(model_path).exists():
            raise ValueError(f"Model file not found. Proverite da li postoji fajl u folderu 'weights'.")

    print(f"  Model putanja: {model_path}")

    model = get_image_captioning_model(config, caption_tokenizer.get_vocab_size()).to(device)

    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state['model_state_dict'])
    model.eval()
    print("Model uspesno ucitan!\n")

    print("Učitavanje 10 različitih slika direktno iz foldera...")
    flickr30k_folder = config.get('flickr30k_folder', 'flickr30k')
    test_images = load_test_images_direct(flickr30k_folder, num_images=10)

    print(f"Ucitano {len(test_images)} slika\n")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    results = []


    for idx, img_data in enumerate(test_images):

        image_tensor = transform(img_data['image']).unsqueeze(0)

        generated_caption = generate_caption(
            model, image_tensor, caption_tokenizer, device, config['context_size']
        )

        result = {
            'slika_broj': idx + 1,
            'image_id': img_data['image_id'],
            'image_path': img_data['image_path'],
            'originalni_caption': img_data['ground_truth'],
            'generisani_caption': generated_caption
        }
        results.append(result)

        print(f"SLIKA {idx + 1}:")
        print(f"  Image ID: {img_data['image_id']}")
        print(f"  Putanja: {img_data['image_path']}")
        print(f"  Originalni caption: {img_data['ground_truth']}")
        print(f"  Generisani caption: {generated_caption}")
        print()

    output_file = Path('test_results.json')
    output_data = {
        'timestamp': datetime.now().isoformat(),
        'model_path': str(model_path),
        'broj_slika': len(results),
        'rezultati': results
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)


    images_folder = Path('test_images')
    images_folder.mkdir(exist_ok=True, parents=True)


    for idx, img_data in enumerate(test_images):
        image_filename = f"slika_{idx + 1}_{img_data['image_id']}.png"
        image_path = images_folder / image_filename
        img_data['image'].save(image_path)
        print(f"Sacuvano: {image_filename}")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore')
    main()