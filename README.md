# text_anomaly_detection_assignment

Model weights google drive link: https://drive.google.com/drive/folders/1rg7Jj0WtZlAIZtMd_QRRvRwQfryEeCdP?usp=drive_link
(Reason: Each .pt file exceeded 100 Mb upload limit of Github)
--
This project has two anomaly detection methods:

1. PaDiM (feature based)
2. GANomaly (GAN based)

Both use OCR to find the text region in each label, whiten everything outside that region, and then run anomaly detection.

---

1. INSTALLING DEPENDENCIES

---

Use Python 3.9 or newer.

Install these libraries :

pip install numpy
pip install opencv-python
pip install matplotlib
pip install pillow
pip install torch torchvision
pip install easyocr

---

2. DATA EXPECTED BY THE SCRIPTS

---

The scripts expect this minimum structure:

data/good/        -all good images used for training
data/test/good/   -good images for testing
data/test/bad/    -bad images for testing

Images can be gray or RGB. The code converts to grayscale internally and then applies OCR and whitening.

---

3. RUNNING PaDiM

---

Files: padim/padim_train.py and padim/padim_test.py

A) Train PaDiM and evaluate on data/test

From the project root (Mowito_Assignment), run:

python padim_train.py --good_dir data/good --test_dir data/test --out_dir padim/padim_run_results

What this does:

* Uses images in data/good/ as normal data.
* Fits PaDiM statistics.
* Calibrates a threshold from data/test/good/.
* Evaluates on both data/test/good/ and data/test/bad/.
* Saves results in padim/padim_run_results/.

B) Test PaDiM on a single image

Use this when you already have padim_stats.pt and threshold.txt in padim/padim_run_results/.

Example command:

python padim_test.py --image path/to/your_image.png --stats_path padim/padim_run_results/padim_stats.pt --threshold_path padim/padim_run_results/threshold.txt

This script prints whether the image is predicted GOOD or BAD and also produces a visualization (or saves it, depending on how you coded it).

---

4. RUNNING GANomaly

---

Files: ganomaly_detection.py and gan/ganomaly_test.py

The GAN uses images from data/good/ for training and data/test/good + data/test/bad for evaluation. Internally it does:

* OCR to get the text bounding box
* white background outside text
* binarization
* feeding the binary image to the GAN

A) Full evaluation with panels using ganomaly_detection.py

This script expects a folder with at least best_model.pt and a threshold value. In your case this is gan/ganomaly_run_128/.

If threshold.txt does not exist yet inside gan/ganomaly_run_128/, create it and put a single number inside (for example 0.02). That number is the anomaly threshold in latent space.

Then run:

python ganomaly_detection.py --run_dir gan/ganomaly_run_128 --test_dir data/test

The script:

* Loads best_model.pt and threshold.txt from gan/ganomaly_run_128/
* Applies OCR + whitening + binarization on data/test/good and data/test/bad
* Computes anomaly scores and heatmaps
* Saves everything inside a subfolder such as gan/ganomaly_run_128/gan_eval/ (or whatever output folder is defined inside your script)

Inside that output folder you will see:

* preprocessed/good/ and preprocessed/bad/ → final binary images that go into the GAN
* heatmap/good/ and heatmap/bad/ → reconstruction-error heatmaps
* mask/good/ and mask/bad/ → binary masks derived from heatmaps
* results/good/ and results/bad/ → 4-panel visualizations per image
* scores.csv → per-image scores and predictions

B) Standard test on data/test using ganomaly_test.py

This is usually a simpler script that loads a model and tests on the test data.

Typical usage:

python gan/ganomaly_test.py --test_dir data/test --model_path gan/ganomaly_run_128/best_model.pt --threshold 0.02 --out_dir gan/ganomaly_run_128/test_outputs

If your ganomaly_test.py instead reads the threshold from a file, you may have a flag like:

--threshold_path gan/ganomaly_run_128/threshold.txt

After this script runs, check gan/ganomaly_run_128/test_outputs/ (or whatever output directory you pass) for:

* preprocessed images (binary, white background)
* heatmaps
* masks
* any additional visualizations or text metrics the script writes

---

5. QUICK COMMAND SUMMARY

---

Install dependencies:

pip install numpy opencv-python matplotlib pillow torch torchvision easyocr

Train and evaluate PaDiM:

python padim/padim_train.py --good_dir data/good --test_dir data/test --out_dir padim/padim_run_results

Test PaDiM on a single image:

python padim/padim_test.py --image path/to/image.png --stats_path padim/padim_run_results/padim_stats.pt --threshold_path padim/padim_run_results/threshold.txt

Full GANomaly evaluation with panels:

python ganomaly_detection.py --run_dir gan/ganomaly_run_128 --test_dir data/test

Standard GANomaly test on data/test:

python ganomaly_test.py --test_dir data/test --model_path gan/ganomaly_run_128/best_model.pt --threshold 0.02 --out_dir gan/ganomaly_run_128/test_outputs





