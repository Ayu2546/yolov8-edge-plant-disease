from pathlib import Path
import numpy as np
from PIL import Image
from ultralytics.data.augment import classify_transforms
from check_inference import preprocess_image


def main():
    image_dir = Path("data/strawberry/test/healthy")

    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not image_paths:
        raise FileNotFoundError(
            f"No images found in: {image_dir}"
        )

    transform = classify_transforms(size=224)

    max_differences = []
    mean_differences = []
    all_close_count = 0

    for image_path in image_paths:
        with Image.open(image_path) as image:
            image = image.convert("RGB")

            original = (
                transform(image)
                .unsqueeze(0)
                .numpy()
                .astype(np.float32)
            )

            new = preprocess_image(image, size=224)

        if original.shape != new.shape:
            raise ValueError(
                f"Shape mismatch: {image_path}"
            )

        difference = np.abs(original - new)

        max_differences.append(float(difference.max()))
        mean_differences.append(float(difference.mean()))

        if np.allclose(original, new, atol=1e-5):
            all_close_count += 1

    print(f"Images tested: {len(image_paths)}")
    print(
        f"Maximum difference: "
        f"{max(max_differences):.8f}"
    )
    print(
        f"Average mean difference: "
        f"{np.mean(mean_differences):.8f}"
    )
    print(
        f"All-close images: "
        f"{all_close_count}/{len(image_paths)}"
    )


if __name__ == "__main__":
    main()