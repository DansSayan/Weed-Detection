
import cv2
import random
from pathlib import Path

ROOT = Path(
    r"C:\Users\SAYAN\OneDrive\Desktop\Project\major project\Weed Detection\datasets\raw\Weed-crop dataset\Weed-crop RGB dataset\Black bean"
)

class_names = [
    "Blackbean", "Canola", "Corn", "Field Pea",
    "Flax", "Horseweed", "Kochia", "Lentil",
    "Ragweed", "Redroot Pigweed", "Soybean",
    "Sugar beet", "Waterhemp"
]

images = list(ROOT.glob("*.jpg"))

selected = random.sample(images, min(5, len(images)))

for image_path in selected:

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    h, w = image.shape[:2]

    label_path = image_path.with_suffix(".txt")

    if not label_path.exists():
        continue

    with open(label_path) as f:

        for line in f:

            values = line.split()

            cls = int(values[0])
            xc, yc, bw, bh = map(float, values[1:])

            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)

            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)

            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                image,
                class_names[cls],
                (x1, max(20, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2
            )

    cv2.imshow(image_path.name, image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
