<div align="center">

<h1>SpecStega: Provably Secure Linguistic Steganography Based on Speculative Sampling in Asymmetric Resource Scenarios</h1>

<p>
  Jun Jiang, Kejiang Chen*, Yuang Qi, Jiawei Zhao, Weiming Zhang, Nenghai Yu.
</p>
</div>

## Description and Requirements
### Hardware dependencies
- A modern multi-core CPU, e.g. this paper limits the running environment to an Intel(R) Xeon(R) Gold 5220R CPU with 6 cores and 24GB RAM to simulate the operating environment of edge devices.
- An NVIDIA GPU with sufficient VRAM is required for running the large language models. An NVIDIA RTX A6000 (48GB) was used for the paper’s experiments.

### Software dependencies
- SLURM (Simple Linux Utility for Resource Management): Available options, used to strictly limit the operating environment.
- Conda version = 25.7.0
- Python version = 3.12.0
- PyTorch with CUDA 12.8 version.
- All other Python dependencies are listed in `requirements.txt`.

### Models
The artifact is designed to work with Hugging Face-compatible causal language models. We employ the `Qwen/Qwen3-14B` model as the large language model, while `Qwen/Qwen3-0.6B` model as the small language model. All the models can be automatically downloaded from Hugging Face through the built-in functions of the transformer package in the code.

### Datasets
The artifact uses the commonly available open-source datasets: the collection of open-ended questions `vblagoje/lfqa` and movie reviews `IMDb`. All the models can be automatically downloaded from Hugging Face through the built-in functions of the datasets package in the code.

## Artifact Installation and Configuration
After downloading the zip file from the website, we offer the following steps to configure the environment:
1. Unzip the artifact:
```bash
unzip SpecStega.zip
cd SpecStega
```

2. Create the Python environment using conda:
```bash
conda create -n specstega python=3.12.0 -y
conda activate specstega
```

3. Install required Python packages using the provided `requirements.txt` file.
```bash
pip install -r requirements.txt
pip install pyldpc --no-build-isolation
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
```

4. Generate encrypted secret messages.
```bash
cd key_data
python key_generate.py && python ldpc_2560.py
cd ..
```

The `key_data` folder stores cryptographic keys and secret messages. The `utils` folder encapsulates the core modules and utility functions of the SpecStega. Moreover, two main programs and two visualized demo programs are provided:
- `main.py`: Running the large/small language model entirely on the GPU;
- `main_cpu.py`: Running the large language model on the GPU, while running the small language model via the CPU to simulate edge device environments.
- `single_test_gradio.py`: Message embedding and extraction.
- `single_extract_gradio.py`: Only for message extraction.

## Experiment Workflow
We have provided two testing schemes. During the first run, it takes a considerable amount of time to download the model and dataset from HuggingFace:

### Option 1 (Quick Test, just a easy demo.)
We implemented two visualized demo to display the embedding and extraction of secret messages using Gradio.
Please note that this demo is intended solely to illustrate the text generation quality and message extraction speed. Therefore, the embedded secret message is fixed at 11 bits, and the (16,11) SECDED Hamming code is employed for error correction.
After completing the aforementioned environment configuration, it can run the following program:

```bash
# Embedding and Extracting Messages on the server end.
python single_test_gradio.py

# Extracting Messages on the edge devices.
python single_extract_gradio.py 
```

### Option 2 (Corresponding to Table 2 in the paper)
We have provided the test scripts for two datasets to generate sufficient test samples:
```bash
# IMDb datasets.
nohup bash imdb_run.sh > imdb_run.txt 

# LFQA datasets.
nohup bash lfqa_run.sh > lfqa_run.txt
```

However, if you don't have a good CPU environment, it is not recommended to run multiple processes simultaneously. For convenience, the main program in the above bash script can be changed from `main_cpu.py` to `main.py (default)` which runs the small model using the GPU. The raw data results after running are stored in the output folder while the evaluation results are shown in `lfqa_run.txt` or `imdb_run.txt`.
