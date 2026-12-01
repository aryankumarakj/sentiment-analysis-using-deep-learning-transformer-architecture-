# SentimentScope: IMDB Sentiment Analysis

SentimentScope is a PyTorch project that classifies IMDB movie reviews as positive or negative. The Jupyter notebook builds and trains a custom transformer classifier using the `bert-base-uncased` tokenizer.

## Project files

The project files are supplied in `sentiment analysis udacity project.zip`:

- `SentimentScope_completed.ipynb` — the complete data preparation, exploration, model, training, and evaluation workflow.
- `sentimentscope_best_model.pt` — a saved model checkpoint from the completed run.

## Run the notebook

### 1. Extract the project ZIP

Extract `sentiment analysis udacity project.zip`. Open a terminal in the extracted `sentiment analysis udacity project` folder so the notebook and its output checkpoint are kept together.

### 2. Install Jupyter and the Python dependencies

Create and activate a Python environment if desired, then install the packages:

```bash
python -m pip install jupyter torch numpy pandas seaborn matplotlib transformers scikit-learn tqdm
```

The notebook also runs `%pip install seaborn matplotlib transformers scikit-learn tqdm` in its setup cell. PyTorch is needed to run the model; install a build suitable for your operating system and GPU from the [PyTorch installation guide](https://pytorch.org/get-started/locally/) if the command above does not install the right build.

### 3. Get the IMDB dataset

The project ZIP does **not** include the dataset. Download the Stanford Large Movie Review Dataset archive:

<https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz>

Place `aclImdb_v1.tar.gz` beside `SentimentScope_completed.ipynb` in the extracted project folder. The notebook extracts it automatically to `/tmp/sentimentscope-data` on Linux/macOS. If you are using another environment, edit the `DATA_DIR` and `archive_candidates` settings in the dataset setup cell as needed.

### 4. Start Jupyter and run all cells

From the extracted project folder, run:

```bash
jupyter notebook
```

Open `SentimentScope_completed.ipynb`, choose the Python 3 kernel, and select **Kernel → Restart & Run All** (or **Run → Run All Cells**). The first run needs an internet connection to download the tokenizer files for `bert-base-uncased`. A CUDA-capable GPU is recommended for training; the notebook also supports CPU, but training will take longer.

The notebook trains for 8 epochs, evaluates the best validation checkpoint on the held-out test set, and writes the resulting checkpoint to `sentimentscope_best_model.pt` in the notebook's working directory. Running all cells trains the model again; the checkpoint already in the ZIP is a saved result, not a replacement for the IMDB dataset.

## Results

The completed notebook run reports **78.00% best validation accuracy** and **77.16% test accuracy**, exceeding the notebook's 75% target. Results can vary if you train again, for example due to different hardware or package versions.

## Model overview

- **Task:** binary positive/negative sentiment classification
- **Dataset:** 25,000 IMDB training reviews and 25,000 test reviews
- **Tokenizer:** Hugging Face `bert-base-uncased`
- **Model:** custom transformer classifier implemented in PyTorch
- **Input length:** 128 tokens
- **Training:** 8 epochs, with a stratified validation split from the training set
