- audio url list: https://huggingface.co/datasets/KeisukeMiyamoto/ja-audio-url-list
- Nemotron 3 Diarization (batch size 16, FP16): https://github.com/KeisukeMiyamoto1324/nemotron-diarization-trt.git

音声ファイルのデコードには torchcodex を利用する。
パイプライン全体で音声実時間の10000倍の速さでの処理を目標とする。