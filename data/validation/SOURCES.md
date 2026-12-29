# Independent evaluation media

Downloaded 2026-09-08 solely for local evaluation; not training data.

- `urfd-fall-01.mp4` and `urfd-adl-01.mp4`: [UR Fall Detection Dataset, University of Rzeszow](https://fenix.ur.edu.pl/~mkepski/ds/uf.html). Video previews contain depth on the left and RGB on the right; validation crops only the RGB half. Dataset license: CC BY-NC-SA 4.0, non-commercial academic use. Cite Bogdan Kwolek and Michal Kepski, *Human fall detection on embedded platform using depth maps and wireless accelerometer*, Computer Methods and Programs in Biomedicine 117(3), 2014, pp. 489–501. Original URLs: `https://fenix.ur.edu.pl/~mkepski/ds/data/fall-01-cam0.mp4` and `https://fenix.ur.edu.pl/~mkepski/ds/data/adl-01-cam0.mp4`.
- `umn-crowd.avi`: [University of Minnesota Monitoring Human Activity: Detection of Events](https://mha.cs.umn.edu/proj_events.shtml), unusual crowd activity demonstration. Original URL: `https://mha.cs.umn.edu/Movies/Crowd-Activity-All.avi`. The video includes the authors' abnormal-activity text overlay; the validation ignores/masks that annotation and tests tracked movement, not the text. Retained locally for evaluation; no redistribution license is assumed.

Do not redistribute this folder as unrestricted project assets. These clips are demonstrations, not a complete accuracy benchmark.

- `dog.jpg`: public [Darknet object-detection example](https://github.com/pjreddie/darknet/blob/master/data/dog.jpg); used as a real-image animal/vehicle detection check, not as an animal-movement video benchmark.
- `esc50.csv`, `esc50-dog.wav`, `esc50-fireworks.wav`, `esc50-glass.wav`: [Karol J. Piczak's ESC-50 environmental sound dataset](https://github.com/karolpiczak/ESC-50). Original filenames respectively `1-100032-A-0.wav`, `1-115545-A-48.wav`, `1-20133-A-39.wav`. Cite Karol J. Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia 2015. ESC-50 is distributed under CC BY-NC 3.0 (individual ESC-10 samples have additional terms in the source repository); retained for local non-commercial evaluation only. No real gunshot sample is included: fireworks must not be reported as validated gunshot recognition.

Continuation holdout checks use five additional original ESC-50 fold-2 files under the same terms: `2-117615-A-48.wav` (fireworks), `2-108760-A-14.wav` (chirping birds), `2-101676-A-10.wav` (rain), `2-106014-A-44.wav` (engine), and `2-109759-A-26.wav` (laughter). Downloaded from the repository's `audio/` directory; metadata labels checked against `esc50.csv`.
