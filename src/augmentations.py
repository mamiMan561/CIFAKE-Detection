import io
import random
import torch

from PIL import Image
from torchvision import transforms, datasets 
from torch.utils.data import Dataset


# Degradation Parameters

JPEG_QUALITY = 50

BLUR_KERNEL_SIZE = 5
BLUR_SIGMA = 1.0

NOISE_STD = 0.05

DEGRADATION_TYPES = ["clean", "jpeg", "blur", "noise"]
DEGRADATION_PROBS = [0.4, 0.2, 0.2, 0.2]


class JPEGCompression:
    def __init__ (self, quality=50):
        self.quality = quality
        
    def __call__(self, image): # This allows to run once the object is defined
        buffer = io.BytesIO() # creates an in-memory binary stream that behaves similarly to a file
        image.save(buffer, format="JPEG", quality = self.quality) # encodes the original image into JPEG format at the specified quality level
        buffer.seek(0) # rewind the position to the begining
        
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")

# ==========================================
# Gaussian Blur
# ==========================================

# A built-in implementation in torchvision
gaussian_blur = transforms.GaussianBlur(kernel_size=BLUR_KERNEL_SIZE, sigma=(BLUR_SIGMA, BLUR_SIGMA))


# Gaussian Noise
class GaussianNoise:
    def __init__(self, mean=0.0, std=0.05):
        self.mean = mean
        self.std = std
        
    def __call__(self, tensor):
        noise = (torch.randn_like(tensor) * self.std + self.mean)
        noise_tensor = tensor + noise
        
        return torch.clamp(noise_tensor, min=0.0, max=1.0)



# Random Degradation Augmentation
class DegradationAugmentation:

    def __init__(self):
        self.jpeg = JPEGCompression(quality=JPEG_QUALITY)

        self.blur = gaussian_blur
        self.noise = GaussianNoise(std=NOISE_STD)

        self.to_tensor = transforms.ToTensor()

    def __call__(self, image):

        degradation = random.choices(
            DEGRADATION_TYPES,
            weights=DEGRADATION_PROBS,
            k=1
        )[0]

        if degradation == "jpeg":
            image = self.jpeg(image)

        elif degradation == "blur":
            image = self.blur(image)

        # Convert PIL image to tensor
        tensor = self.to_tensor(image)

        if degradation == "noise":
            tensor = self.noise(tensor) # once is selected add a noise

        return tensor
    
   
# Implementing reproducible test degradation 
class DegradedTestDataset(Dataset):
    def __init__(self, root, condition="clean", seed=42, post_transform=None):
        condition = condition.lower()
        
        if condition not in DEGRADATION_TYPES: 
            raise ValueError(f"Unsupported degradation: {condition}")
        
        self.dataset = datasets.ImageFolder(root=root)
        self.condition = condition
        self.seed = seed
        self.post_transform = post_transform
        
        self.jpeg = JPEGCompression(quality=JPEG_QUALITY)
        self.blur = gaussian_blur
        self.to_tensor = transforms.ToTensor()

        self.classes = self.dataset.classes
        self.class_to_idx = self.dataset.class_to_idx
        self.targets = self.dataset.targets
        self.samples = self.dataset.samples
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):

        image, label = self.dataset[index]

        # Apply degradation at original resolution
        if self.condition == "jpeg":
            image = self.jpeg(image)

        elif self.condition == "blur":
            image = self.blur(image)

        # Convert PIL image to tensor
        tensor = self.to_tensor(image)
        
        # Deterministic Gaussian noise
        if self.condition == "noise":
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.seed + index)
            
            noise = torch.randn(tensor.shape, generator=generator, dtype=tensor.dtype) * NOISE_STD
            tensor = torch.clamp(tensor + noise, min=0.0, max=1.0)
            
        # Optional model-specific preprocessing
        if self.post_transform is not None:
            tensor = self.post_transform(tensor)

        return tensor, label    
