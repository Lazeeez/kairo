# Kairo

**A private AI command bar for Windows 11.** Press `Ctrl+Shift+Space` in any app to ask a question, translate, dictate,
or search your own documents. The AI models run on your PC.

[日本語](README.ja.md) · [User guide](docs/GUIDE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Privacy and security](docs/PRIVACY_SECURITY.md) · [Architecture](docs/ARCHITECTURE.md)

## What it does

- **Works on what is in front of you.** Kairo can read selected text, the clipboard or a part of the screen you draw
  around. It can also explain an error, tidy an email or turn notes into a task list.
- **Translates between English and Japanese.** `Ctrl+Shift+J` translates the selected text in place.
- **Listens.** Dictate in English or Japanese, or let it take notes in a meeting without a bot joining the call.
- **Searches your documents.** Add PDFs, Markdown, code or whole folders. Changed files are indexed again on their own.
- **Makes room for other apps.** It frees GPU memory when a game runs full screen, when another app needs the memory, or
  after five idle minutes.

**Your questions stay on the PC** unless you turn on cloud answers, which are off by default. Even then, a prompt in which
Kairo finds personal data is kept local. That check [can miss things](docs/PRIVACY_SECURITY.md#3-known-limits).

## Get started

You need Windows 11, the .NET 8 SDK, Python, and about 8 GB of disk space for the language models plus room for the
smaller ones and the build. Kairo was built and measured on a laptop with a 6 GB NVIDIA RTX 4050. Without a usable GPU it
runs on the processor, about 12 times slower.

```powershell
git clone https://github.com/Lazeeez/kairo
cd kairo
.\Setup-Kairo.ps1     # downloads and checks the models, builds Kairo and runs the tests
.\Launch-Kairo.ps1    # starts Kairo
```

Then press `Ctrl+Shift+Space`. Type `/` to see the built-in commands.

Setup checks every model against the signed list in this repository. Kairo checks again before it loads one, and refuses a
model that has been changed or that nobody you trust has signed.

## How fast it is

Measured on 23 December 2026 on one laptop (Intel i5-13420H, RTX 4050 Laptop GPU, 32 GB of memory), one run each:

| Language model | Used for | Speed on the GPU | Time to first word | Size |
|---|---|---:|---:|---:|
| **Qwen2.5-1.5B** (Fast) | Short questions and summaries | 91.9 tokens/s | 181 ms | 1.34 GB |
| **Qwen3-4B** (Smart) | Translations and longer questions | 47.9 tokens/s | 439 ms | 3.05 GB |
| **Phi-4-mini** (optional) | When you choose it | 55.1 tokens/s | 398 ms | 3.41 GB |

- **On the processor**, the Fast model writes 7.9 tokens/s and starts after 710 ms. A follow-up question starts after
  424 ms instead of 3,396 ms, because Kairo keeps the earlier conversation in memory. This works only on the processor.
- **Document search** takes 2.9 ms (95th percentile) over 25,000 passages and finds 99.0% of the true nearest matches.
  This was measured on random vectors, so it says nothing about how good the results are on real documents.

[All measurements and how they were made](docs/BENCHMARKS.md)

## Limits

- **Answer quality has only been spot-checked**, with 8 prompts per model that nobody rated by hand. Kairo picked the right
  kind of task for 80% of 80 held-out prompts. [Details](docs/EVALUATION.md)
- **The Fast model is poor at Japanese.** Kairo uses the Smart model for translations, and warns you when the Fast model
  has to answer instead.
- **Tested on one laptop with an NVIDIA GPU.** Other DirectX 12 GPUs may work. NPUs are not supported.
- **The document index is not encrypted**, and any program running under your Windows account can read it. The chat history
  is encrypted, but only against other accounts.

## Learn more

| Document | What is in it |
|---|---|
| [User guide](docs/GUIDE.md) | Every feature, shortcut and command, and starting Kairo when you sign in |
| [Benchmarks](docs/BENCHMARKS.md) | Speed on GPU and processor, small models, document search |
| [Model checks](docs/EVALUATION.md) | How the three language models and the task detection did |
| [Privacy and security](docs/PRIVACY_SECURITY.md) | What stays local, the threat model and known gaps |
| [Architecture](docs/ARCHITECTURE.md) | The programs, how a request flows, memory use |
| [Design decisions](docs/adr/) | Six short records of why Kairo is built this way |

[KAIRO_SHOWCASE_REPORT.html](docs/KAIRO_SHOWCASE_REPORT.html) is an interactive overview. Open it from your copy of the
repository, because GitHub shows only its source.

## License

[MIT](LICENSE)
