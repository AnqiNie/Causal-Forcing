git config --global user.email "kunh6414@gmail.com"
git config --global user.name "yukunhuang"

cp /efs/yukunhuang/tool/count_items.sh ~
cp /efs/yukunhuang/tool/fast_ls.sh ~
cp /efs/yukunhuang/.ssh/* ~/.ssh/

ln -s /efs/yukunhuang/github ~/github
ln -s /efs/yukunhuang/project ~/project
ln -s /efs/yukunhuang/dataset ~/dataset

code \
  --install-extension ms-python.python \
  --install-extension ms-python.debugpy \
  --install-extension ms-python.vscode-pylance \
  --install-extension ms-python.vscode-python-envs \
  --install-extension ms-toolsai.jupyter \
  --install-extension ms-toolsai.jupyter-keymap \
  --install-extension ms-toolsai.jupyter-renderers \
  --install-extension ms-toolsai.vscode-jupyter-cell-tags \
  --install-extension ms-toolsai.vscode-jupyter-slideshow

cd "$(dirname "${BASH_SOURCE[0]}")/.."
uv sync

source /tmp/uv-venv/bin/activate
uv pip install jupyter
deactivate

# cd /local-ssd
# git clone git@git.tencent.com:yukunhuang/WorldPulse.git

echo "alias dsa='source /tmp/uv-venv/bin/activate'" >> ~/.bashrc
