# User guide

[Project home](../README.md) · [Privacy and security](PRIVACY_SECURITY.md)

- [Shortcuts](#shortcuts)
- [Slash commands](#slash-commands)
- [Ways to ask](#ways-to-ask)
- [Meetings](#meetings)
- [Your documents](#your-documents)
- [Which model answers](#which-model-answers)
- [History](#history)
- [Start Kairo when you sign in](#start-kairo-when-you-sign-in)
- [Command line](#command-line)
- [When something goes wrong](#when-something-goes-wrong)

## Shortcuts

| Shortcut | What it does |
|---|---|
| `Ctrl+Shift+Space` | Shows or hides Kairo. You can change it to `Alt+Space` or `Ctrl+Alt+K`. |
| `Ctrl+Shift+J` | Translates the selected text between English and Japanese, in place. |

## Slash commands

| Command | Result |
|---|---|
| `/jp`, `/en` | Translate into business Japanese or natural English |
| `/fix` | Find the cause of a code error and suggest a fix |
| `/pr` | Review code |
| `/email` | Rewrite an email |
| `/tldr` | Summarise in three points |
| `/tasks` | List the tasks, with owners and deadlines |
| `/csv` | Pull out a table you can save as CSV |
| `/ics` | Draft a calendar invite |
| `/meeting` | Open the meeting notes window |

Create or edit your own in the Slash Command Studio. They are saved in `%LOCALAPPDATA%\Kairo\commands.json`.

Kairo never saves a file or opens an editor by itself. It shows a preview first, and you approve it.

## Ways to ask

- **Selected text and clipboard.** Kairo picks up the text you selected in the app you came from.
- **Screen snip.** Draw around part of the screen. Windows reads the text in it (English and Japanese), and two local
  models describe the picture.
- **Voice.** Speak, and Kairo stops recording when you do. Whisper turns the speech into text on your PC.
- **Pen.** Sketch or write in the scratchpad.

## Meetings

Kairo records the computer's sound and your microphone separately, so the notes show who spoke: `[Meeting]` or `[You]`.
You can ask what you missed, get a summary or a task list, save the notes as Markdown, or add them to your documents.
Nothing joins the call. Tell the other people that you are recording, and check the rules that apply to you.

## Your documents

Drop PDFs, Markdown, code or folders onto Kairo. It skips files that have not changed and watches folders for new
versions, including saves that replace a file by renaming it. Kairo reads up to 40,000 characters per document.
Folder scans skip `bin`, `obj`, `.git` and `node_modules`. The Knowledge Base window lists what is indexed and
lets you try a search by meaning, by keyword or both.

Questions that match your documents are always answered on the PC. The index is stored
[without encryption](PRIVACY_SECURITY.md#3-known-limits) in `%LOCALAPPDATA%\Kairo`.

## Which model answers

| Situation | Model |
|---|---|
| Most questions | Fast (Qwen2.5-1.5B) |
| Translations, code explanations, prompts over 220 characters, or your choice | Smart (Qwen3-4B) |
| Your choice only | Phi-4-mini |
| On battery, GPU at 82 °C or hotter, too little free GPU memory, or no Smart model | Fast instead of Smart, with a warning if you asked for a translation |
| Battery saver on or battery at 20% or less, GPU at 88 °C or hotter, under 1.6 GB of free GPU memory or 2 GB of free memory, or no usable GPU | Fast on the processor, which is slower |

A larger model that is already loaded keeps answering while the PC is plugged in, because switching takes about two seconds.
Choosing Smart yourself works on battery too, unless battery saver is on.

The Inspector shows which model answered and why, along with GPU temperature, memory and speed. Add `/think` to make the
Smart model reason before it answers, which takes longer.

**Cloud answers** need two steps: turn off *Strict Local-Only* and enter your own OpenAI-compatible address and key. The
key is kept in memory and never saved. In practice Kairo [rarely sends anything to the cloud](EVALUATION.md#intent-router),
even when this is on.

## History

You can search earlier conversations. The history is encrypted for your Windows account, which protects it from other
accounts but not from programs that run as you.

## Start Kairo when you sign in

```powershell
.\packaging\install-service.ps1      # adds a scheduled task that runs as you, no administrator rights needed
.\packaging\uninstall-service.ps1    # removes it
```

Versions before this one installed a Windows service that Kairo could never connect to. If you have it, run
`uninstall-service.ps1` as administrator first.

## Command line

After a build, `kairo.exe` is in `src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0`.

| Command | What it does |
|---|---|
| `kairo probe` | Shows the GPU, temperature, memory, battery and Windows text-recognition languages |
| `kairo verify` | Checks the signature and files of all 18 models |
| `kairo trust-key <file.pem>` | Trusts a key that signs models on this PC |
| `kairo ask "question"` | Answers a question. Add `--fast`, `--smart` or `--phi4` to choose the model. |
| `kairo rag-ingest <file or folder>` | Adds files to your documents |
| `kairo rag-ask "question"` | Answers from your documents |
| `kairo rag-remove`, `kairo rag-health` | Removes a source, or checks the index |
| `kairo bench`, `kairo bench-kv` | Repeat the [benchmarks](BENCHMARKS.md) |
| `kairo eval-intents` | Repeats the [task detection check](EVALUATION.md#intent-router) |
| `kairo diagnose` | Saves a support file without prompts, clipboard text or recordings |

Run the tests with `dotnet test Kairo.sln -c Release` and `pytest python`.

To see Kairo's own events in Windows Performance Analyzer, record with
`wpr -start packaging\Kairo.wprp!KairoOnDeviceAI -filemode`.

## When something goes wrong

- **"Model files are missing".** The models are too large for Git. Run `.\Setup-Kairo.ps1`.
- **Kairo refuses a model.** Its file changed, or the key that signed it is not trusted. Run `.\Setup-Kairo.ps1` to
  download damaged files again.
- **You want to train the four small helper models yourself.** Run `.\Setup-Kairo.ps1 -TrainHelperModels`. It installs
  PyTorch and signs a model list of your own, `models\manifest.local.json`, with a key made on your PC. To go back to the
  published models, delete that file and run setup again.
- **The first answer is slow.** Kairo checks each model file once after it starts. In four tests this added 2 to 9
  seconds.
- **Anything else.** Run `kairo diagnose`, look at what is in the file, and attach it to a
  [new issue](https://github.com/Lazeeez/kairo/issues).
