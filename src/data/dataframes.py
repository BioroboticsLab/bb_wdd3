import torchvision.transforms as T
from src.utils.data_utils import balance_sample, cap_lab_samples_by_dance
from src.utils.video_utils import train_val_split_videos


def prepare_dataframes(config, data, seed):
    """Split the annotation table into train and test windows, with the same steps as main.py.

    main.py and the crop cache builder both call this, so they always see the same windows.
    Returns (train_df, test_df, train_videos).
    """
    # Stratified video-level split (stem-based to prevent info-leak between variants):
    # All resolution/fps variants of the same source video go to the same split.
    train_videos, _ = train_val_split_videos(
        data['video_name'].unique(),
        train_ratio=config['data']['train_ratio'],
        seed=seed
    )

    train_df = data[data['video_name'].isin(train_videos)].reset_index(drop=True)
    test_df = data[~data['video_name'].isin(train_videos)].reset_index(drop=True)

    # Balance/subsample data
    if config['data']['data_fraction_divisor'] > 1:
        train_df = balance_sample(train_df, config['data']['data_fraction_divisor'])

    # Cap specific over-represented labs (train only -- val/test stays on the
    # true, natural distribution so it remains a fair comparison point).
    if config['data'].get('lab_caps'):
        train_df = cap_lab_samples_by_dance(
            train_df, config['data']['lab_caps'],
            n_duration_bins=config['data'].get('n_duration_bins', 3),
            seed=seed,
        )

    return train_df, test_df, train_videos


def build_transforms(config):
    """The train and test transforms, same as in main.py (kept here for the cache builder and its test)."""
    size = (config['augmentations']['width'], config['augmentations']['height'])
    train_tf = T.Compose([T.ToPILImage(), T.Resize(size), T.Grayscale(num_output_channels=3), T.ToTensor()])
    test_tf = T.Compose([T.ToPILImage(), T.Resize(size), T.Grayscale(num_output_channels=3), T.ToTensor(),
                         T.Normalize(mean=config['augmentations']['mean'], std=config['augmentations']['std'])])
    return train_tf, test_tf
