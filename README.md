# llm-bench-lab

llm-bench-lab finds fast settings for running a language model with llama.cpp on your own computer: it tries settings one after another, measures each, and gives you the command to copy. If you use llama-swap, it can also tell you whether anything is faster than what you run now.

## What you need

- Linux. It does not run on Windows or macOS.
- A graphics card. It has been used with an AMD card (ROCm). NVIDIA and Intel cards should work through llama.cpp but have not been tried. It cannot measure without a graphics card, or with only the graphics built into the processor.
- [llama.cpp](https://github.com/ggml-org/llama.cpp), built for your graphics card, with `llama-server` and `llama-bench`.
- At least one model file (`.gguf`).
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which gets Python and the packages.

On NVIDIA and Intel cards the app cannot read how much graphics memory a run used, or the card's temperature and power. It relies on its own estimate of what fits, and results show no free graphics memory.

## Install

Open a terminal and run:

```sh
git clone https://github.com/xeiyra/llm-bench-lab.git
cd llm-bench-lab
./install.sh
```

It asks where llama.cpp is, where your models are, and for your llama-swap config if you use one. Press Enter to accept the suggestion in brackets. It writes your answers to `config.toml` in the same folder. It does not use `sudo`. Outside this folder, only uv keeps its own files (its downloads, and Python if it has to fetch one).

To install without questions:

```sh
./install.sh --llama ~/llama.cpp --models ~/models
```

## First use

1. Stop anything that uses the graphics card. **llama-swap must be stopped while measuring**, not only idle.
2. Run `./start.sh`. The page opens in your browser at `http://127.0.0.1:8310`. Stop the app with Ctrl+C in the terminal.
3. Choose **Find settings for a model**.
4. Pick the model and the context size (how much text it can keep in mind). Quick tries fewer settings than Full.
5. Press **Start measuring**. It can take hours; the page shows the longest it expects. You can close the page, but leave the app running and do no other heavy work.
6. Copy the command from the result.

**Improve what I run now** appears when a llama-swap config is set. It measures one of your entries and tells you whether to switch. The app never changes your llama-swap config.

The page only answers on your own computer. Results are kept in the `data` folder.

## Change settings

Edit `config.toml`, then stop the app and start it again. `config.example.toml` explains each line. You do not need to run the install script again.

The app looks for llama.cpp builds and models at its first start. After you add a model, build llama.cpp again or change a folder, open **Advanced view** and press **Scan roots** on the Models page or **Detect builds** on the Builds page.

## Common problems

| What you see | What to do |
|---|---|
| "uv is not installed" | Install uv from the link above, open a new terminal and try again. |
| "No llama.cpp build was found" | Check `engines_dir` in `config.toml`, then press **Detect builds** on the Builds page. |
| "No models yet" | Check `model_roots` in `config.toml`, then press **Scan roots** on the Models page. |
| "This llama.cpp build sees no graphics card" | Run `llama-bench --list-devices`. If your card is not listed, build llama.cpp with support for it. |
| "llama-swap is running" or "Another program is using the graphics card" | Stop that program, then press **Try again** on the results page. |
| "does not fit in the memory" | Choose a smaller context size, `q4_0` under Options, or a smaller model file. |
| "Another program uses port 8310" | Set `bind_port` in `config.toml` to another number. |

## Uninstall

Stop the app, then run:

```sh
./uninstall.sh
```

It removes the installed packages and your settings. It asks separately before deleting your results, and keeps them unless you say yes. Delete the folder afterwards to remove the app itself.

## More

[docs/reference.md](docs/reference.md) lists the pages, the API, every setting and how to run the tests.

## License

[MIT](LICENSE)
