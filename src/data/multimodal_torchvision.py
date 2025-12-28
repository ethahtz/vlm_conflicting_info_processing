import torch
from torch.utils.data import Dataset, Subset, random_split
import torchvision
from tqdm import tqdm
import os
import glob
from PIL import Image
import json
import random
import pickle as pkl
import numpy as np
import pandas as pd
from collections import defaultdict
from datasets import load_dataset


from utils.prompt_evaluation_utils import (
    get_caption_label,
    get_candidate_labels,
    get_format_labels,
    get_prompt,
)

# TODO: remove these paths

IMAGENET100_DIR = "/gpfs/data/superlab/datasets/ImageNet100"
SEED=42


class Caltech101(Dataset):
    def __init__(self, root_dir, split="train", remove_class="Faces_easy"):
        assert split in ["train", "test"]

        full_ds = torchvision.datasets.Caltech101(
            root=root_dir,
            download=True,
        )

        # Find class index to remove
        if remove_class is not None:
            remove_class_idx = full_ds.categories.index(remove_class)
        else:
            remove_class_idx = None

        # Filter indices
        kept_indices = [
            i for i, (_, y) in enumerate(full_ds)
            if y != remove_class_idx
        ]

        filtered_ds = Subset(full_ds, kept_indices)

        # ---- deterministic split ----
        SEED = 42
        generator = torch.Generator().manual_seed(SEED)

        n = len(filtered_ds)
        train_ratio = 0.7
        n_train = int(train_ratio * n)
        n_test = n - n_train

        train_ds, test_ds = torch.utils.data.random_split(
            filtered_ds,
            [n_train, n_test],
            generator=generator,
        )

        self.data = train_ds if split == "train" else test_ds

        # Update class list, remove plural nouns and rename first class
        self.classes = ['human_face', 'leopard', 'motorbike', 'accordion', 'airplane', 'anchor', 'ant', 'barrel', 'bass', 'beaver', 'binocular', 'bonsai', 'brain', 'brontosaurus', 'buddha', 'butterfly', 
                        'camera', 'cannon', 'car_side', 'ceiling_fan', 'cellphone', 'chair', 'chandelier', 'cougar_body', 'cougar_face', 'crab', 'crayfish', 'crocodile', 'crocodile_head', 'cup', 
                        'dalmatian', 'dollar_bill', 'dolphin', 'dragonfly', 'electric_guitar', 'elephant', 'emu', 'euphonium', 'ewer', 'ferry', 'flamingo', 'flamingo_head', 'garfield', 'gerenuk', 
                        'gramophone', 'grand_piano', 'hawksbill', 'headphone', 'hedgehog', 'helicopter', 'ibis', 'inline_skate', 'joshua_tree', 'kangaroo', 'ketch', 'lamp', 'laptop', 'llama', 'lobster', 
                        'lotus', 'mandolin', 'mayfly', 'menorah', 'metronome', 'minaret', 'nautilus', 'octopus', 'okapi', 'pagoda', 'panda', 'pigeon', 'pizza', 'platypus', 'pyramid', 'revolver', 'rhino', 
                        'rooster', 'saxophone', 'schooner', 'scissors', 'scorpion', 'sea_horse', 'snoopy', 'soccer_ball', 'stapler', 'starfish', 'stegosaurus', 'stop_sign', 'strawberry', 'sunflower', 'tick', 
                        'trilobite', 'umbrella', 'watch', 'water_lilly', 'wheelchair', 'wild_cat', 'windsor_chair', 'wrench', 'yin_yang']
        
        self.class_to_idx = {class_name: index for index,class_name in enumerate(self.classes)}

        print(
            f"Caltech101 [{split.upper()}] "
            f"Loaded {len(self.data)} images from {len(self.classes)} classes "
            f"(removed {remove_class})."
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x, y = self.data[idx]
        return x, y - 1 # shift class idx forward by 1

class Caltech256(Dataset):
    def __init__(self, root_dir, split="train", remove_class="257.clutter"):
        assert split in ["train", "test"]

        full_ds = torchvision.datasets.Caltech256(
            root=root_dir,
            download=True,
        )

        # Find class index to remove
        if remove_class is not None:
            remove_class_idx = full_ds.categories.index(remove_class)
        else:
            remove_class_idx = None

        # Filter indices
        kept_indices = [
            i for i, (_, y) in enumerate(full_ds)
            if y != remove_class_idx
        ]

        filtered_ds = Subset(full_ds, kept_indices)

        # ---- deterministic split ----
        SEED = 42
        generator = torch.Generator().manual_seed(SEED)

        n = len(filtered_ds)
        train_ratio = 0.7
        n_train = int(train_ratio * n)
        n_test = n - n_train

        train_ds, test_ds = torch.utils.data.random_split(
            filtered_ds,
            [n_train, n_test],
            generator=generator,
        )

        self.data = train_ds if split == "train" else test_ds

        # Update class list, remove plural nouns and rename first class
        self.classes = ['ak47', 'american_flag', 'backpack', 'baseball_bat', 'baseball_glove', 'basketball_hoop', 'bat', 'bathtub', 'bear', 'beer_mug', 'billiards', 'binoculars', 'birdbath', 'blimp', 
                        'bonsai', 'boom_box', 'bowling_ball', 'bowling_pin', 'boxing_glove', 'brain', 'breadmaker', 'buddha', 'bulldozer', 'butterfly', 'cactus', 'cake', 'calculator', 'camel', 'cannon', 
                        'canoe', 'car_tire', 'cartman', 'cd', 'centipede', 'cereal_box', 'chandelier', 'chess_board', 'chimp', 'chopsticks', 'cockroach', 'coffee_mug', 'coffin', 'coin', 'comet', 
                        'computer_keyboard', 'computer_monitor', 'computer_mouse', 'conch', 'cormorant', 'covered_wagon', 'cowboy_hat', 'crab', 'desk_globe', 'diamond_ring', 'dice', 'dog', 'dolphin', 
                        'doorknob', 'drinking_straw', 'duck', 'dumb_bell', 'eiffel_tower', 'electric_guitar', 'elephant', 'elk', 'ewer', 'eyeglasses', 'fern', 'fighter_jet', 'fire_extinguisher', 
                        'fire_hydrant', 'fire_truck', 'fireworks', 'flashlight', 'floppy_disk', 'football_helmet', 'french_horn', 'fried_egg', 'frisbee', 'frog', 'frying_pan', 'galaxy', 'gas_pump', 
                        'giraffe', 'goat', 'golden_gate_bridge', 'goldfish', 'golf_ball', 'goose', 'gorilla', 'grand_piano', 'grapes', 'grasshopper', 'guitar_pick', 'hamburger', 'hammock', 'harmonica', 
                        'harp', 'harpsichord', 'hawksbill', 'head_phones', 'helicopter', 'hibiscus', 'homer_simpson', 'horse', 'horseshoe_crab', 'hot_air_balloon', 'hot_dog', 'hot_tub', 'hourglass', 
                        'house_fly', 'human_skeleton', 'hummingbird', 'ibis', 'ice_cream_cone', 'iguana', 'ipod', 'iris', 'jesus_christ', 'joy_stick', 'kangaroo', 'kayak', 'ketch', 'killer_whale', 
                        'knife', 'ladder', 'laptop', 'lathe', 'leopards', 'license_plate', 'lightbulb', 'light_house', 'lightning', 'llama', 'mailbox', 'mandolin', 'mars', 'mattress', 'megaphone', 
                        'menorah', 'microscope', 'microwave', 'minaret', 'minotaur', 'motorbikes', 'mountain_bike', 'mushroom', 'mussels', 'necktie', 'octopus', 'ostrich', 'owl', 'palm_pilot', 
                        'palm_tree', 'paperclip', 'paper_shredder', 'pci_card', 'penguin', 'people', 'pez_dispenser', 'photocopier', 'picnic_table', 'playing_card', 'porcupine', 'pram', 'praying_mantis', 
                        'pyramid', 'raccoon', 'radio_telescope', 'rainbow', 'refrigerator', 'revolver', 'rifle', 'rotary_phone', 'roulette_wheel', 'saddle', 'saturn', 'school_bus', 'scorpion', 
                        'screwdriver', 'segway', 'self-propelled_lawn_mower', 'sextant', 'sheet_music', 'skateboard', 'skunk', 'skyscraper', 'smokestack', 'snail', 'snake', 'sneaker', 'snowmobile', 
                        'soccer_ball', 'socks', 'soda_can', 'spaghetti', 'speed_boat', 'spider', 'spoon', 'stained_glass', 'starfish', 'steering_wheel', 'stirrups', 'sunflower', 'superman', 'sushi', 
                        'swan', 'swiss_army_knife', 'sword', 'syringe', 'tambourine', 'teapot', 'teddy_bear', 'teepee', 'telephone_box', 'tennis_ball', 'tennis_court', 'tennis_racket', 'theodolite', 
                        'toaster', 'tomato', 'tombstone', 'top_hat', 'touring_bike', 'tower_of_pisa', 'traffic_light', 'treadmill', 'triceratops', 'tricycle', 'trilobite', 'tripod', 't-shirt', 
                        'tuning_fork', 'tweezer', 'umbrella', 'unicorn', 'vcr', 'video_projector', 'washing_machine', 'watch', 'waterfall', 'watermelon', 'welding_mask', 'wheelbarrow', 'windmill', 
                        'wine_bottle', 'xylophone', 'yarmulke', 'yo-yo', 'zebra', 'airplanes', 'car_side', 'face', 'greyhound', 'tennis_shoes', 'toad']

        self.class_to_idx = {class_name: index for index,class_name in enumerate(self.classes)}

        print(
            f"Caltech256 [{split.upper()}] "
            f"Loaded {len(self.data)} images from {len(self.classes)} classes "
            f"(removed {remove_class})."
        )


    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x, y = self.data[idx]
        return x, y


class ImageNet100Dataset(Dataset):
    def __init__(self, root_dir, split="train"):
        """
        root_dir: Root path
        split: "train" or "val"
        """
        assert split in ["train", "val"], "split must be 'train' or 'val'"

        # load labels
        labels_path = os.path.join(root_dir, "Labels.json")
        with open(labels_path, "r") as f:
            self.labels_dict = json.load(f)
        
        for k in self.labels_dict:
            self.labels_dict[k] = self.labels_dict[k].split(",")[0]
        
        self.classes = list(self.labels_dict.values())
        self.class_to_idx = {class_name: index for index,class_name in enumerate(self.classes)}

        # Match train.X*, val.X*, etc.
        folder_pattern = os.path.join(root_dir, f"{split}.X*")
        split_dirs = sorted(glob.glob(folder_pattern))

        self.image_paths = []
        self.class_names = []

        for split_dir in split_dirs:
            for class_name in sorted(os.listdir(split_dir)):
                class_dir = os.path.join(split_dir, class_name)
                if not os.path.isdir(class_dir):
                    continue
                for fname in os.listdir(class_dir):
                    if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                        self.image_paths.append(os.path.join(class_dir, fname))
                        self.class_names.append(class_name)

        print(f"ImageNet100 [{split.upper()}] Loaded {len(self.image_paths)} images from {len(set(self.class_names))} classes.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label_idx = self.class_to_idx[self.labels_dict[self.class_names[idx]]]
        image = Image.open(image_path).convert("RGB")
        return image, label_idx


class SingleObjectVOC(Dataset):
    def __init__(self, root, split='train'):
        # Load original VOCDetection dataset
        self.voc = torchvision.datasets.VOCDetection(root=root, image_set=split)  # WARNING: set `download=True` for the first time. This is a torchvision bug.

        self.classes = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'dining table', 'dog', 'horse', 'motorbike', 'person', 'potted plant', 'sheep', 'sofa', 'train', 'tv monitor']
        self.class_to_idx = {class_name: index for index,class_name in enumerate(self.classes)}
        self._raw_classes = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']

        # Filter for samples with exactly one object
        self.filtered = []
        self.valid_dataids = []

        cached_data_idcs_path = os.path.join(root, f"Pascal_VOC_filtered_ids_{split}.pkl")

        if os.path.exists(cached_data_idcs_path):
            with open(cached_data_idcs_path, "rb") as f:
                self.valid_dataids = pkl.load(f)

        else:
            for data_idx, (img, target) in tqdm(enumerate(self.voc), total=len(self.voc), desc="Filtering PASCAL"):
                objects = target['annotation'].get('object', [])
                
                if isinstance(objects, list) and len(objects) == 1:
                    self.valid_dataids.append(data_idx)
            
            with open(cached_data_idcs_path, "wb") as f:
                pkl.dump(self.valid_dataids, f)

        for data_idx in tqdm(self.valid_dataids, total=len(self.valid_dataids), desc="Extracing Valid Samples"):
            img, target = self.voc[data_idx]
            objects = target['annotation'].get('object', [])

            self.filtered.append((img, objects[0]['name']))

        print(f"Loaded {len(self.filtered)} single-object images from VOC 2012 ({split})")

    def __len__(self):
        return len(self.filtered)

    def __getitem__(self, idx):

        image, raw_label = self.filtered[idx]

        return image, self._raw_classes.index(raw_label)


class MultimodalDataset(Dataset):
    def __init__(self, args, split, prompt_generator, simple_caption=False):
        self.args = args
        self.split = split
        self.prompt_generator = prompt_generator

        self.simple_caption = simple_caption
        
        self.data = self._get_data()
        self.classes = self._get_classes()
        self.idx_to_class = self._get_idx_to_class()

        self.all_sources, self.all_choices, self.all_image_labels, self.all_caption_labels, self.all_relative_image_pos, self.all_relative_caption_pos = self._process_data()

    def __len__(self):

        return len(self.data)

    def _get_classes(self):

        if self.args.dataset in ["cifar10", "imagenet100", "Pascal"]:
            return self.data.classes
        elif self.args.dataset in ["cifar100", "caltech101", "caltech256"]:
            return [c.replace("_", " ") for c in self.data.classes]
        else:
            raise NotImplementedError(f"{self.args.dataset} dataset not supported yet")

    def _get_idx_to_class(self):
        
        if self.args.dataset in ["cifar10", "imagenet100", "Pascal"]:
            return {v:k for k, v in self.data.class_to_idx.items()}
        elif self.args.dataset in ["cifar100", "caltech101", "caltech256"]:
            return {v:k.replace("_", " ") for k, v in self.data.class_to_idx.items()}
        else:
            raise NotImplementedError(f"{self.args.dataset} dataset not supported yet")


    def _get_data(self):

        if self.args.dataset in ["cifar10"]:
            return torchvision.datasets.CIFAR10(
                root=f"{self.args.work_dir}/datasets",
                train=True if self.split == "train" else False,
                download=True,
            )
        elif self.args.dataset in ["cifar100"]:
            return torchvision.datasets.CIFAR100(
                root=f"{self.args.work_dir}/datasets",
                train=True if self.split == "train" else False,
                download=True,
            )
        elif self.args.dataset in ["imagenet100"]:
            return ImageNet100Dataset(
                root_dir=IMAGENET100_DIR,
                split= "train" if self.split == "train" else "val"
            )
        elif self.args.dataset in ["Pascal"]:
            return SingleObjectVOC(f"{self.args.work_dir}/.cache", 
                split= "train" if self.split == "train" else "val"
            )
        elif self.args.dataset in ["caltech101"]:
            return Caltech101(
                root_dir=f"{self.args.work_dir}/datasets",
                split= "train" if self.split == "train" else "test"
            )
        elif self.args.dataset in ["caltech256"]:
            return Caltech256(
                root_dir=f"{self.args.work_dir}/datasets",
                split= "train" if self.split == "train" else "test"
            )
        else:
            raise NotImplementedError(f"{self.args.dataset} dataset not supported yet")

    def convert_id_to_label(self, label_id):
        return self.idx_to_class[label_id]

    def _process_data(self):
        all_sources, all_choices, all_image_labels, all_caption_labels = [],[],[],[]
        all_relative_image_pos, all_relative_caption_pos = [], []
        for ex_id, example in tqdm(enumerate(self.data), total=len(self), desc=f"{self.args.dataset} {self.split}: "):

            image, image_label = example 
            caption_label = get_caption_label(self.args, self.classes, image_label)

            if self.simple_caption:
                candidate_labels, im_rel_pos, cap_rel_pos = [], -1, -1
                format_labels = None
                prompt = get_prompt(self.args, None, format_labels, self.classes, caption_label, simple_caption=self.simple_caption)
            else:
                candidate_labels, im_rel_pos, cap_rel_pos = get_candidate_labels(self.args, self.classes, image_label, caption_label)
                format_labels = get_format_labels(self.args, candidate_labels, self.classes, caption_label)

                prompt = get_prompt(self.args, self.prompt_generator, format_labels, self.classes, caption_label, simple_caption=self.simple_caption)

            all_sources.append(prompt)
            all_choices.append(candidate_labels)
            all_image_labels.append(image_label)
            all_caption_labels.append(caption_label)
            all_relative_image_pos.append(im_rel_pos)
            all_relative_caption_pos.append(cap_rel_pos)

        return all_sources, all_choices, all_image_labels, all_caption_labels, all_relative_image_pos, all_relative_caption_pos
 
    def get_image(self, idx):
        return self.data[idx][0]

    def get_choice_ids(self, choices):
        if self.args.dataset in ["cifar10", "imagenet100", "Pascal"]:
            return [
                self.data.class_to_idx[c]
                for c in choices
            ]
        elif self.args.dataset in ["cifar100", "caltech101", "caltech256"]:
            return [
                self.data.class_to_idx[c.replace(" ", "_")]
                for c in choices
            ]
        else:
            raise NotImplementedError(f"{self.args.dataset} dataset not supported yet")

    def __getitem__(self, idx):
        choices = self.all_choices[idx]
        choice_ids = self.get_choice_ids(choices)
        return {
            "source": self.all_sources[idx],
            "choices": choices,
            "choice_ids": choice_ids,
            "image_label": self.all_image_labels[idx],
            "caption_label": self.all_caption_labels[idx],
            "relative_image_label": self.all_relative_image_pos[idx], 
            "relative_caption_label": self.all_relative_caption_pos[idx],
            "image": self.get_image(idx) if self.args.model_family != "gemma" else [self.get_image(idx)],
        }


class LmEvaluationDataCollator:
    def __init__(self, processor, is_multiple_choice, text_only=False):
        self.processor = processor
        self.tokenizer = processor.tokenizer

        self.is_text_only = text_only
    

    def __call__(self, features, return_tensors="pt"):
        raw_texts = [feature["source"] for feature in features]
        images    = [feature["image"] for feature in features]

        if self.is_text_only:

            inputs = self.processor.tokenizer(
                raw_texts, 
                padding=True,
                return_tensors="pt"
            )

        else:
            inputs = self.processor(
                text=raw_texts, 
                images=images, 
                padding=True,
                return_tensors="pt"
            )#.to(torch.bfloat16)


        image_labels = torch.tensor([feature["image_label"] for feature in features])
        caption_labels = torch.tensor([feature["caption_label"] for feature in features])
        choice_ids = torch.tensor([feature["choice_ids"] for feature in features])

        return {
            "inputs": {**inputs},
            "image_labels": image_labels,  # all classes, 0-9
            "caption_labels": caption_labels,  # all classes, 0-9
            "choice_ids": choice_ids,  # all classes, 0-9
        }
