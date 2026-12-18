from setuptools import find_packages, setup

setup(
    name="lambda-grpo",
    version="1.0.0",
    description="lambda-Controlled GRPO for flow-matching text-to-image models",
    packages=find_packages(include=["flow_grpo", "flow_grpo.*"]),
    python_requires=">=3.10",
    install_requires=[
        "torch==2.6.0",
        "torchvision==0.21.0",
        "diffusers==0.33.1",
        "transformers==4.40.0",
        "tokenizers==0.19.1",
        "accelerate==1.4.0",
        "peft==0.10.0",
        "huggingface-hub==0.29.1",
        "sentencepiece",
        "protobuf",
        "numpy==1.26.4",
        "pandas==2.2.3",
        "matplotlib==3.10.0",
        "pillow==10.4.0",
        "tqdm",
        "requests",
        "absl-py",
        "ml_collections",
        "wandb",
        "python-Levenshtein",
    ],
    extras_require={
        # OCR reward; PaddleOCR runs on the CPU in a child process.
        "ocr": ["paddlepaddle==2.6.2", "paddleocr==2.9.1"],
        # Only needed with train.use_8bit_adam=True.
        "8bit": ["bitsandbytes"],
    },
)
