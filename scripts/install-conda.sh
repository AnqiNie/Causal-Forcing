conda create -p ./conda_envs/worldpulse python=3.12
conda activate ./conda_envs/worldpulse

# For Nvidia B300, we need to install PyTorch with CUDA 13.0 and Triton 3.6.0, so PyTorch 2.10 is the highest compatible version.
uv pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install torchcodec==0.10 --index-url=https://download.pytorch.org/whl/cpu

uv pip install -r requirements.txt

pip install git+https://github.com/openai/CLIP.git

pip install git+https://github.com/dao-ailab/flash-attention.git --no-build-isolation
