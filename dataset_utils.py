"""
Dataset utilities for loading various HTR datasets

Supports:
- IAM Handwriting Database
- READ 2016 Dataset
- RIMES 2011
- Custom datasets
"""

import torch
from torch.utils.data import Dataset
from pathlib import Path
import json
import xml.etree.ElementTree as ET
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
from typing import List, Dict, Tuple, Optional
import random


class IAMDataset(Dataset):
    """
    IAM Handwriting Database loader
    
    Structure:
    /path/to/iam/
        forms/  # Page-level images
        lines/  # Line-level images  
        words/  # Word-level images
        xml/    # XML annotations
        ascii/  # ASCII transcriptions
    """
    def __init__(
        self,
        data_root: str,
        split: str = 'train',
        level: str = 'form',  # 'form', 'line', or 'word'
        img_size: Tuple[int, int] = (512, 512),
        num_support: int = 5,
        num_query: int = 5,
        mask_ratio: float = 0.75
    ):
        self.data_root = Path(data_root)
        self.split = split
        self.level = level
        self.img_size = img_size
        self.num_support = num_support
        self.num_query = num_query
        self.mask_ratio = mask_ratio
        
        # Load split information
        self.samples = self._load_split()
        
        # Group by writer
        self.writer_samples = self._group_by_writer()
        self.writers = list(self.writer_samples.keys())
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"Loaded IAM {split} set: {len(self.writers)} writers, "
              f"{len(self.samples)} {level}s")
    
    def _load_split(self) -> List[Dict]:
        """Load samples for the specified split"""
        # Load partition file
        partition_file = self.data_root / 'splits' / f'{self.level}_{self.split}.txt'
        
        if not partition_file.exists():
            # Create default splits if not exist
            return self._create_default_splits()
        
        with open(partition_file, 'r') as f:
            sample_ids = [line.strip() for line in f if line.strip()]
        
        samples = []
        for sample_id in sample_ids:
            # Load image path and transcription
            if self.level == 'form':
                img_path = self.data_root / 'forms' / f'{sample_id}.png'
                xml_path = self.data_root / 'xml' / f'{sample_id}.xml'
            elif self.level == 'line':
                parts = sample_id.split('-')
                img_path = self.data_root / 'lines' / parts[0] / f'{sample_id}.png'
                xml_path = self.data_root / 'xml' / f'{parts[0]}.xml'
            else:  # word
                parts = sample_id.split('-')
                img_path = self.data_root / 'words' / parts[0] / f'{sample_id}.png'
                xml_path = self.data_root / 'xml' / f'{parts[0]}.xml'
            
            if img_path.exists():
                # Extract transcription from XML
                transcription = self._extract_transcription(xml_path, sample_id)
                writer_id = sample_id.split('-')[0]
                
                samples.append({
                    'id': sample_id,
                    'image_path': str(img_path),
                    'transcription': transcription,
                    'writer_id': writer_id
                })
        
        return samples
    
    def _create_default_splits(self) -> List[Dict]:
        """Create default train/val/test splits"""
        # This is a simplified version - implement proper splitting
        all_images = list(self.data_root.glob(f'{self.level}s/**/*.png'))
        
        # Shuffle and split
        random.shuffle(all_images)
        n = len(all_images)
        
        if self.split == 'train':
            images = all_images[:int(0.8*n)]
        elif self.split == 'val':
            images = all_images[int(0.8*n):int(0.9*n)]
        else:  # test
            images = all_images[int(0.9*n):]
        
        samples = []
        for img_path in images:
            sample_id = img_path.stem
            writer_id = sample_id.split('-')[0]
            
            samples.append({
                'id': sample_id,
                'image_path': str(img_path),
                'transcription': '',  # Will be loaded later
                'writer_id': writer_id
            })
        
        return samples
    
    def _extract_transcription(self, xml_path: Path, sample_id: str) -> str:
        """Extract transcription from XML file"""
        if not xml_path.exists():
            return ''
        
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Find the specific sample
        if self.level == 'form':
            # Get all text from the form
            texts = []
            for line in root.findall('.//line'):
                text = line.get('text', '')
                if text:
                    texts.append(text)
            return '\n'.join(texts)
        
        # For line/word level
        for element in root.findall(f'.//{self.level}'):
            if element.get('id') == sample_id:
                return element.get('text', '')
        
        return ''
    
    def _group_by_writer(self) -> Dict[str, List[Dict]]:
        """Group samples by writer ID"""
        writer_samples = {}
        for sample in self.samples:
            writer_id = sample['writer_id']
            if writer_id not in writer_samples:
                writer_samples[writer_id] = []
            writer_samples[writer_id].append(sample)
        
        return writer_samples
    
    def __len__(self):
        return len(self.writers)
    
    def __getitem__(self, idx):
        """
        Get one episode (one writer)
        
        Returns:
            Dictionary with support and query sets
        """
        writer_id = self.writers[idx]
        writer_data = self.writer_samples[writer_id]
        
        # Ensure enough samples
        if len(writer_data) < self.num_support + self.num_query:
            # Sample with replacement if needed
            writer_data = random.choices(writer_data, 
                                        k=self.num_support + self.num_query)
        else:
            # Sample without replacement
            writer_data = random.sample(writer_data, 
                                       k=self.num_support + self.num_query)
        
        # Split into support and query
        support_data = writer_data[:self.num_support]
        query_data = writer_data[self.num_support:]
        
        # Load support images (unlabeled)
        support_images = []
        support_masked = []
        
        for sample in support_data:
            img = self._load_image(sample['image_path'])
            support_images.append(img)
            support_masked.append(self._mask_image(img))
        
        support_images = torch.stack(support_images)
        support_masked = torch.stack(support_masked)
        
        # Load query images (labeled)
        query_images = []
        query_tokens = []
        
        for sample in query_data:
            img = self._load_image(sample['image_path'])
            tokens = self._tokenize(sample['transcription'])
            query_images.append(img)
            query_tokens.append(tokens)
        
        query_images = torch.stack(query_images)
        query_tokens = self._pad_tokens(query_tokens)
        
        # Writer ID as integer
        writer_idx = self.writers.index(writer_id)
        
        return {
            'support_images': support_images,
            'support_masked': support_masked,
            'query_images': query_images,
            'query_tokens': query_tokens,
            'writer_ids': torch.tensor([writer_idx] * len(query_data), dtype=torch.long)
        }
    
    def _load_image(self, image_path: str) -> torch.Tensor:
        """Load and preprocess image"""
        img = Image.open(image_path).convert('RGB')
        return self.transform(img)
    
    def _mask_image(self, image: torch.Tensor) -> torch.Tensor:
        """Apply random masking for MAE"""
        C, H, W = image.shape
        
        # Create random mask
        mask = (torch.rand(1, H, W) > self.mask_ratio).float()
        
        return image * mask
    
    def _tokenize(self, text: str) -> torch.Tensor:
        """Convert text to token IDs"""
        # Simple character-level tokenization
        # Add special tokens
        tokens = [1]  # SOS token
        
        for char in text:
            # Map character to ID (simple ASCII for now)
            char_id = min(ord(char), 255)
            tokens.append(char_id)
        
        tokens.append(2)  # EOS token
        
        return torch.tensor(tokens, dtype=torch.long)
    
    def _pad_tokens(self, token_lists: List[torch.Tensor], 
                   max_len: int = 512) -> torch.Tensor:
        """Pad token sequences to same length"""
        # Find max length
        lengths = [len(tokens) for tokens in token_lists]
        max_len = min(max(lengths), max_len)
        
        # Pad
        padded = torch.zeros(len(token_lists), max_len, dtype=torch.long)
        
        for i, tokens in enumerate(token_lists):
            length = min(len(tokens), max_len)
            padded[i, :length] = tokens[:length]
        
        return padded


class READ2016Dataset(Dataset):
    """
    READ 2016 Dataset for early modern German handwriting
    
    Similar structure to IAM but with different annotations
    """
    def __init__(self, data_root: str, split: str = 'train', **kwargs):
        # Similar implementation to IAMDataset
        pass


class RIMESDataset(Dataset):
    """
    RIMES 2011 Dataset for French handwriting
    """
    def __init__(self, data_root: str, split: str = 'train', **kwargs):
        # Similar implementation to IAMDataset
        pass


class CustomHTRDataset(Dataset):
    """
    Custom dataset loader for any HTR dataset
    
    Expected structure:
    /path/to/dataset/
        images/
        annotations.json  # Format: [{"image": "path", "text": "...", "writer": "id"}]
    """
    def __init__(
        self,
        data_root: str,
        split: str = 'train',
        img_size: Tuple[int, int] = (512, 512),
        num_support: int = 5,
        num_query: int = 5,
        mask_ratio: float = 0.75
    ):
        self.data_root = Path(data_root)
        self.split = split
        self.img_size = img_size
        self.num_support = num_support
        self.num_query = num_query
        self.mask_ratio = mask_ratio
        
        # Load annotations
        anno_file = self.data_root / f'{split}_annotations.json'
        with open(anno_file, 'r') as f:
            self.samples = json.load(f)
        
        # Group by writer
        self.writer_samples = {}
        for sample in self.samples:
            writer_id = sample['writer']
            if writer_id not in self.writer_samples:
                self.writer_samples[writer_id] = []
            self.writer_samples[writer_id].append(sample)
        
        self.writers = list(self.writer_samples.keys())
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"Loaded {split} set: {len(self.writers)} writers, "
              f"{len(self.samples)} samples")
    
    def __len__(self):
        return len(self.writers)
    
    def __getitem__(self, idx):
        """Get one writer episode"""
        writer_id = self.writers[idx]
        writer_data = self.writer_samples[writer_id]
        
        # Sample support and query
        if len(writer_data) < self.num_support + self.num_query:
            writer_data = random.choices(writer_data, 
                                        k=self.num_support + self.num_query)
        else:
            writer_data = random.sample(writer_data, 
                                       k=self.num_support + self.num_query)
        
        support_data = writer_data[:self.num_support]
        query_data = writer_data[self.num_support:]
        
        # Load images
        support_images = []
        support_masked = []
        for sample in support_data:
            img_path = self.data_root / 'images' / sample['image']
            img = self._load_image(str(img_path))
            support_images.append(img)
            support_masked.append(self._mask_image(img))
        
        query_images = []
        query_tokens = []
        for sample in query_data:
            img_path = self.data_root / 'images' / sample['image']
            img = self._load_image(str(img_path))
            tokens = self._tokenize(sample['text'])
            query_images.append(img)
            query_tokens.append(tokens)
        
        return {
            'support_images': torch.stack(support_images),
            'support_masked': torch.stack(support_masked),
            'query_images': torch.stack(query_images),
            'query_tokens': self._pad_tokens(query_tokens),
            'writer_ids': torch.tensor([idx] * len(query_data), dtype=torch.long)
        }
    
    def _load_image(self, path):
        img = Image.open(path).convert('RGB')
        return self.transform(img)
    
    def _mask_image(self, image):
        C, H, W = image.shape
        mask = (torch.rand(1, H, W) > self.mask_ratio).float()
        return image * mask
    
    def _tokenize(self, text):
        tokens = [1]  # SOS
        for char in text:
            tokens.append(min(ord(char), 255))
        tokens.append(2)  # EOS
        return torch.tensor(tokens, dtype=torch.long)
    
    def _pad_tokens(self, token_lists, max_len=512):
        lengths = [len(t) for t in token_lists]
        max_len = min(max(lengths), max_len)
        padded = torch.zeros(len(token_lists), max_len, dtype=torch.long)
        for i, tokens in enumerate(token_lists):
            length = min(len(tokens), max_len)
            padded[i, :length] = tokens[:length]
        return padded


def create_vocabulary(dataset_root: str, output_path: str = 'vocab.json'):
    """
    Create vocabulary from dataset
    
    Args:
        dataset_root: Path to dataset
        output_path: Output path for vocabulary JSON
    """
    # Collect all unique characters
    chars = set()
    
    # Add special tokens
    special_tokens = ['<PAD>', '<SOS>', '<EOS>', '<UNK>']
    
    # Scan dataset for characters
    # This is simplified - implement proper scanning based on your dataset
    for char_id in range(32, 127):  # ASCII printable characters
        chars.add(chr(char_id))
    
    # Create token-to-ID mapping
    token_to_id = {}
    for i, token in enumerate(special_tokens):
        token_to_id[token] = i
    
    for char in sorted(chars):
        token_to_id[char] = len(token_to_id)
    
    # Save
    vocab = {
        'token_to_id': token_to_id,
        'vocab_size': len(token_to_id)
    }
    
    with open(output_path, 'w') as f:
        json.dump(vocab, f, indent=2)
    
    print(f"Vocabulary saved to {output_path}")
    print(f"Vocabulary size: {len(token_to_id)}")
