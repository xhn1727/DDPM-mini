from torch.utils.data import Dataset
from torchvision import transforms


class DDPMImageDataset(Dataset):
    def __init__(self, source, image_size=32, channels=1, horizontal_flip=False, return_labels=False):

        self.source = source    
        if getattr(source, "transform", None) is not None:
            raise ValueError("Create the source dataset with transform=None")

        self.image_size = image_size
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        
        self.channels = channels
        if channels not in (1, 3):
            raise ValueError("channels must be 1 (grayscale) or 3 (RGB)")

        self.horizontal_flip = horizontal_flip
        self.return_labels = return_labels

        self.mode = "L" if channels == 1 else "RGB"

        steps = [transforms.Resize(image_size),
                 transforms.CenterCrop(image_size)]

        if horizontal_flip:
            steps.append(transforms.RandomHorizontalFlip())

        steps.extend([transforms.ToTensor(), 
                      transforms.Normalize((0.5,) * channels, (0.5,) * channels)])

        self.transform = transforms.Compose(steps)

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):

        sample = self.source[index]

        if isinstance(sample, (tuple, list)):
            image, label = sample
        else:
            image, label = sample, None

        if self.return_labels and label is None:
            raise ValueError("return_labels=True requires a source with labels")

        image = image.convert(self.mode)
        image = self.transform(image)

        if self.return_labels:
            return image, label

        return image
