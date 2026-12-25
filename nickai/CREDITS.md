# Credits and licences

* **Garlic LLM**: the GPU inference engine that runs on the console, the tokenizer, the compiled GPU kernels and the quantization format. GPL-3.0. This project is a fork/extension and ships a modified copy of the engine inside the console app (`app/` overlay, hooks for memory and fault handling).
* **Qwen3.5** (Alibaba Qwen): the models, Apache-2.0. Converted weights stay under the model's licence.
* **Nemotron Labs Dory 2.0 4B** (NVIDIA): the model, OpenMDW 1.1. No weights are included here. Our reference implementation follows the equations as read in the llama.cpp pull request 32766 and shares no code with it.
* **OpenOrbis PS4 toolchain** and its samples: build tools and the package skeleton. **OpenSSL** (Apache-2.0) for SHA-256. **nlohmann/json** (MIT).
* **Inter** (The Inter Project Authors, SIL Open Font License 1.1): the font of the picture on the TV, reduced to the characters it needs; licence in `app/dash/INTER-LICENSE.txt`. **stb_truetype, stb_image, stb_image_write** (Sean Barrett, public domain or MIT) draw it.
* **Garlico** comes from the logo of Garlic LLM by Leonardo Alegría.
* **Python packages** in the hub: aiohttp (Apache-2.0), numpy (BSD), gguf (MIT, from llama.cpp).
* **llama.cpp / GGUF** format documentation, which the importer follows.
* Not affiliated with Sony Interactive Entertainment, Alibaba, Docker or Ollama. Run this only on consoles and with software you are entitled to use.
