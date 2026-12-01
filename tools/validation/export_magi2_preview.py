"""Convert a downloaded, pinned upstream snapshot to a native media bundle."""
import argparse

from hftrainer.models.magi2_preview.media_bundle import Magi2PreviewMediaBundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    Magi2PreviewMediaBundle.from_upstream(args.source).save_pretrained(args.output)


if __name__ == "__main__":
    main()
