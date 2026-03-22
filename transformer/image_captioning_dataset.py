import torch
import torch.nn as nn
from torch.utils.data import Dataset as TorchDataset
from datasets import load_dataset, Dataset
from tokenizers import Tokenizer
from PIL import Image
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional
import random
from collections import defaultdict
import torchvision.transforms as transforms

def causal_mask(size: int) -> torch.Tensor:
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0

class ImageCaptioningDataset(TorchDataset):

    def __init__(
            self,
            dataset,
            image_tokenizer: Any,
            text_tokenizer: Tokenizer,
            context_size: int,
            image_size: int = 224,
            transform: Optional[transforms.Compose] = None
        ):
        super().__init__()

        self.context_size = context_size
        self.dataset = dataset
        self.text_tokenizer = text_tokenizer
        self.image_size = image_size

        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            self.transform = transform

        self.sos_token = torch.tensor([text_tokenizer.token_to_id('[SOS]')], dtype=torch.int64)
        self.eos_token = torch.tensor([text_tokenizer.token_to_id('[EOS]')], dtype=torch.int64)
        self.pad_token = torch.tensor([text_tokenizer.token_to_id('[PAD]')], dtype=torch.int64)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.dataset[index]

        image = sample.get('image') or sample.get('image_path')

        if isinstance(image, Image.Image):
            image = image.convert('RGB')
        elif isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, dict):
            if 'path' in image:
                image = Image.open(image['path']).convert('RGB')
            elif 'bytes' in image:
                image = Image.open(BytesIO(image['bytes'])).convert('RGB')
            else:
                image = Image.new('RGB', (224, 224), color=(0, 0, 0))
        else:
            image = Image.new('RGB', (224, 224), color=(0, 0, 0))

        image_tensor = self.transform(image)

        caption_text = sample['text'] if 'text' in sample else sample['caption']

        caption_tokens = self.text_tokenizer.encode(caption_text).ids

        caption_num_padding = self.context_size - len(caption_tokens) - 1

        if caption_num_padding < 0:
            caption_tokens = caption_tokens[:self.context_size - 1]
            caption_num_padding = 0

        decoder_input = torch.cat(
            [
                self.sos_token,
                torch.tensor(caption_tokens, dtype=torch.int64),
                torch.tensor([self.pad_token] * caption_num_padding, dtype=torch.int64)
            ],
            dim=0
        )

        label = torch.cat(
            [
                torch.tensor(caption_tokens, dtype=torch.int64),
                self.eos_token,
                torch.tensor([self.pad_token] * caption_num_padding, dtype=torch.int64)
            ],
            dim=0
        )

        decoder_mask = (
            (decoder_input != self.pad_token).unsqueeze(0).int() & 
            causal_mask(decoder_input.size(0))
        )

        assert decoder_input.size(0) == self.context_size
        assert label.size(0) == self.context_size

        return {
            "image": image_tensor,
            "decoder_input": decoder_input,
            "decoder_mask": decoder_mask,
            "label": label,
            "caption_text": caption_text
        }

def load_flickr30k_local(flickr30k_folder: str, max_train: int = None, max_val: int = None, max_test: int = None):

    from pathlib import Path
    import csv
    from datasets import Dataset

    flickr30k_path = Path(flickr30k_folder)

    if not flickr30k_path.exists():
        raise ValueError(f"Flickr30k folder ne postoji: {flickr30k_path}")

    print(f"Loading Flickr30k dataset from: {flickr30k_path}")

    images_folder = None
    for folder_name in ["flickr30k_images", "Images", "images"]:
        potential_folder = flickr30k_path / folder_name
        if potential_folder.exists():
            images_folder = potential_folder
            break

    if images_folder is None:
        raise ValueError(f"Images folder nije pronađen u {flickr30k_path}")

    print(f"Images folder: {images_folder}")

    captions_file = None
    for file_name in ["captions.txt", "results.csv", "results.txt", "token.txt"]:
        potential_file = flickr30k_path / file_name
        if potential_file.exists():
            captions_file = potential_file
            break

    if captions_file is None:
        raise ValueError(f"Captions file nije pronađen u {flickr30k_path}")

    print(f"Captions file: {captions_file}")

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

    print(f"Found {len(image_captions)} images with captions")

    data = []
    image_files = list(images_folder.glob("*.jpg")) + list(images_folder.glob("*.png"))

    for img_file in image_files:
        img_id = img_file.stem
        if img_id in image_captions:
            captions_list = image_captions[img_id]
            for caption in captions_list:
                if caption and caption.strip():
                    data.append({
                        'image_path': str(img_file),
                        'text': caption.strip(),
                        'image_id': img_id
                    })

    print(f"Created {len(data)} image-caption pairs (svaka slika ima više captiona)")

    images_data = defaultdict(list)
    for item in data:
        images_data[item['image_id']].append(item)

    image_ids = list(images_data.keys())
    random.seed(42)
    random.shuffle(image_ids)

    dataset_size = len(image_ids)
    train_size = int(0.8 * dataset_size)
    val_size = int(0.1 * dataset_size)
    test_size = dataset_size - train_size - val_size

    train_image_ids = image_ids[:train_size]
    val_image_ids = image_ids[train_size:train_size + val_size]
    test_image_ids = image_ids[train_size + val_size:]

    train_data = []
    for img_id in train_image_ids:
        train_data.extend(images_data[img_id])

    val_data = []
    for img_id in val_image_ids:
        val_data.extend(images_data[img_id])

    test_data = []
    for img_id in test_image_ids:
        test_data.extend(images_data[img_id])

    if max_train and len(train_data) > max_train:
        train_data = train_data[:max_train]
    if max_val and len(val_data) > max_val:
        val_data = val_data[:max_val]
    if max_test and len(test_data) > max_test:
        test_data = test_data[:max_test]


    def load_image_for_dataset(example):
        from PIL import Image
        img_path = example['image_path']
        try:
            image = Image.open(img_path).convert('RGB')
            return {'image': image}
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")

            return {'image': Image.new('RGB', (224, 224), color=(0, 0, 0))}

    train_dataset = Dataset.from_list(train_data)
    train_dataset = train_dataset.map(load_image_for_dataset)

    val_dataset = Dataset.from_list(val_data)
    val_dataset = val_dataset.map(load_image_for_dataset)

    test_dataset = Dataset.from_list(test_data)
    test_dataset = test_dataset.map(load_image_for_dataset)

    return train_dataset, val_dataset, test_dataset

def load_flickr8k_data(config=None):

    if config and 'flickr30k_folder' in config:
        flickr30k_folder = config['flickr30k_folder']
        if Path(flickr30k_folder).exists():
            return load_flickr30k_local(
                flickr30k_folder,
                max_train=config.get('max_train_samples'),
                max_val=config.get('max_val_samples'),
                max_test=config.get('max_test_samples')
            )

    print("Lokalni folder nije pronađen, pokušavam HuggingFace...")
    try:
        from datasets import load_dataset
        dataset = load_dataset("nlphuji/flickr30k")
        print("Note: Using Flickr30k from HuggingFace")

        train_raw = dataset.get("train", dataset.get("train", []))
        val_raw = dataset.get("validation", train_raw.select(range(200)) if len(train_raw) > 200 else train_raw)
        test_raw = dataset.get("test", train_raw.select(range(200)) if len(train_raw) > 400 else train_raw)

        if config:
            if config.get('max_train_samples') and len(train_raw) > config['max_train_samples']:
                train_raw = train_raw.select(range(config['max_train_samples']))
            if config.get('max_val_samples') and len(val_raw) > config['max_val_samples']:
                val_raw = val_raw.select(range(config['max_val_samples']))
            if config.get('max_test_samples') and len(test_raw) > config['max_test_samples']:
                test_raw = test_raw.select(range(config['max_test_samples']))

        print(f"Loaded {len(train_raw)} training samples")
        print(f"Loaded {len(val_raw)} validation samples")
        print(f"Loaded {len(test_raw)} test samples")

        return train_raw, val_raw, test_raw

    except Exception as e:
        raise ValueError(f"Ne mogu da učitam dataset. Greška: {e}")

def get_caption_tokenizer(config, dataset, force_rewrite: bool = False):
    from pathlib import Path
    from tokenizers.models import WordLevel
    from tokenizers.trainers import WordLevelTrainer
    from tokenizers.pre_tokenizers import Whitespace

    tokenizer_path = Path(config['tokenizer_file'].format('caption'))

    if not Path.exists(tokenizer_path) or force_rewrite:
        print("Building caption tokenizer from dataset...")

        tokenizer = Tokenizer(WordLevel(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()

        trainer = WordLevelTrainer(
            special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"],
            min_frequency=2,
            vocab_size=10000
        )

        def get_all_captions():
            for item in dataset:
                caption = item.get('text', item.get('caption', ''))
                if caption:
                    yield caption

        tokenizer.train_from_iterator(get_all_captions(), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
        print(f"Tokenizer saved to {tokenizer_path}")
    else:
        print(f"Loading tokenizer from {tokenizer_path}")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

    print(f"Caption tokenizer vocabulary size: {tokenizer.get_vocab_size()}")
    return tokenizer

if __name__ == "__main__":

    try:
        train_raw, val_raw, test_raw = load_flickr8k_data()

        print("\nTesting ImageEncoder...")
        from model import ImageEncoder
        image_encoder = ImageEncoder(model_dimension=128)
        dummy_image = torch.randn(1, 3, 224, 224)
        features = image_encoder(dummy_image)
        print(f"Image features shape: {features.shape}")

        print("\nImageCaptioning dataset setup complete!")

    except Exception as e:
        print(f"Error: {e}")
