# Fake News Detection Using Machine Learning

DSC680-T301 Applied Data Science, Project 1 (Milestone 2)
Author: Manoj Shanmugam

## What this project does
This project trains and compares machine learning classifiers that label news articles as real or fake. It also tests whether a model trained on one dataset still works on another, and checks the data for shortcuts (such as publisher tags) that let a model look better than it is.

## Key results
- On the cleaned Kaggle data, Linear SVM was the best model: 98.5% accuracy and F1 of 0.984 on 7,696 held out articles.
- Before cleaning, the subject column alone predicted the label with 100% accuracy, and 98.7% of real articles began with a Reuters dateline. Removing publisher markers lowered Logistic Regression accuracy from 98.6% to 97.6%.
- A model trained on Kaggle fell to 47.2% accuracy on LIAR statements, below the 55.8% from always guessing the larger class.

## Files
- `Manoj_Shanmugam_DSC680_T301_Project_Milestone_2.ipynb`: the full analysis, with outputs.
- `requirements.txt`: Python packages.
- `outputs/`: figures and result tables created by the notebook.

## Data (not included, download from the original sources)
Place the files next to the notebook like this:

    data/
      kaggle/        Fake.csv, True.csv
      liar/          train.tsv, valid.tsv, test.tsv
      fakenewsnet/   politifact_fake.csv, politifact_real.csv, gossipcop_fake.csv, gossipcop_real.csv  (optional)

Sources:
- Kaggle Fake and Real News Dataset: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
- LIAR: https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
- FakeNewsNet: https://github.com/KaiDMML/FakeNewsNet (use the CSV files in its dataset folder)

## How to run
1. Install the packages: `pip install -r requirements.txt`
2. Open the notebook in Jupyter and choose Run All. A full run takes about 20 to 40 minutes. For a quick test, set `SAMPLE_SIZE = 10000` in the settings cell.
3. Figures and tables are written to `outputs/`. The random seed is fixed at 42, so results repeat.
