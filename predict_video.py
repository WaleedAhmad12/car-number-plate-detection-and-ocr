import os

from utils.args import parse_video_args
from utils.utils import get_model, download_video, run_video_prediction


def main():
    args = parse_video_args()

    video_path = download_video(args.video, args.video_output)

    model_path = get_model(args.weights)

    os.makedirs(args.save, exist_ok=True)
    output_path = os.path.join(args.save, args.output_name)

    run_video_prediction(
        model_path=model_path,
        video_path=video_path,
        imgsz=args.imgsz,
        conf=args.conf,
        output_path=output_path,
        use_ocr=args.ocr,
    )


if __name__ == "__main__":
    main()