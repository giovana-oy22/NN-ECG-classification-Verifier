# NN-ECG-classification-Verifier
Bachelor/Master's degree project for Formal Verification in a Systems of Neural Network for Heartbeat Arrythimia Detection in ECG 

## Executando o filtro de restauração AWAM

O exemplo de restauração de imagens está em `MedMNIST/image_restoration/correction_filter.py`. Os comandos abaixo instalam o PyTorch para **CPU**;

No Linux ou macOS, abra um terminal na raiz do repositório e execute:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --timeout 120 --retries 10 --resume-retries 20
python -m pip install numpy matplotlib medmnist --timeout 120 --retries 10 --resume-retries 20
mkdir -p MedMNIST/image_restoration/assets
python MedMNIST/image_restoration/correction_filter.py
```

No Windows PowerShell, use `py -m venv .venv` para criar o ambiente e `.venv\Scripts\Activate.ps1` para ativá-lo. Em seguida, execute os mesmos comandos de instalação, crie a pasta de saída com `New-Item -ItemType Directory -Force MedMNIST/image_restoration/assets` e rode o script com `python MedMNIST/image_restoration/correction_filter.py`.

Na primeira execução, o MedMNIST baixa os conjuntos de dados necessários, então é preciso ter conexão com a internet. O script mostra um gráfico com a imagem original, a imagem com ruído salt-and-pepper, a máscara de ruído e a imagem restaurada. Também salva o resultado em `MedMNIST/image_restoration/assets/awam_filter_example.png`, relativo à raiz do repositório.

No VS Code, selecione o interpretador Python do ambiente `.venv` para que o editor e o terminal usem as dependências instaladas nele.
