conda env create -n 2025ICCV -f 2025ICCV.yml
conda activate 2025ICCV
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113

cd ../
git clone https://github.com/NVIDIA/apex.git
cd apex
# pip install -v --disable-pip-version-check --no-build-isolation --no-cache-dir ./
pip install -v --disable-pip-version-check --no-cache-dir --no-build-isolation --global-option="--cpp_ext" --global-option="--cuda_ext" ./
python setup.py install --cuda_ext

