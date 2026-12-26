# Collab OpenHighs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bizshift/collab-openhighs/blob/main/LTX25_Vercel_Studio.ipynb)

Make AI films with sound, dub them into other languages and chat with a coding model, from one web page that runs on your own Google Colab GPU.

![Clips made with the studio](docs/showcase.jpg)

## What it does

- **Video with sound** from text or from your own picture, using LTX-2.5, at 480p to 1080p.
- **Long films** up to about 100 seconds: one continuous shot, or **Film edit**, which cuts to a new camera angle while the story goes on.
- **Whole scripts.** Paste a text with `SCENE 1`, `SCENE 2` and so on. Each scene becomes its own shot, with only the characters who are in it.
- **Images, voices and dubbing.** Dubbed speech is timed to the original and the background sound is kept.
- **Chat and code** with a page preview, plus an OpenAI-compatible API.
- **MCP server**, so Claude Code, Cursor and other agents can run the studio for you.

![The studio page](docs/app.jpg)

## Install

New here? Follow the short [install and use guide](GUIDE.md).

### The easy way: only a browser

1. [**Open the notebook in Colab**](https://colab.research.google.com/github/bizshift/collab-openhighs/blob/main/LTX25_Vercel_Studio.ipynb).
2. Choose **Runtime > Change runtime type > A100**, or L4 for shorter and smaller clips.
3. Choose **Runtime > Run all**, then press **Open the studio** when the link appears.

That is the whole setup. The first run downloads tens of gigabytes of model weights, so it takes a while. Colab's A100 and L4 GPUs normally need paid compute units.

### Optional: start it from your PC

The PC tools start the studio on Colab for you, and let agents use pictures and folders on your computer.

1. Get the files: **Code > Download ZIP** and unpack it, or

   ```bash
   git clone https://github.com/bizshift/collab-openhighs.git
   ```
2. **Windows:** double-click `install.bat`, then `start.bat`. **Mac or Linux:** run `sh install.sh`, then `sh start.sh`.
3. Colab opens in your browser. Allow the local connection if it asks, and choose an A100 or L4 GPU. The studio link is saved to `studio_url.txt`.

The installer uses [uv](https://docs.astral.sh/uv/) and installs it if it is missing. Python and the packages go into this folder and uv's own cache, so your other Python programs are not touched.

**Your link contains an access key.** Anyone with the full link can use your GPU. To show someone one video, use its Share button.

## Speed

Measured on a Colab A100 with 40 GB, with the model already loaded:

| Video | Time |
|---|---|
| 5 seconds, 720p | about 45 s |
| 5 seconds, 1080p | about 90 s |
| 20 seconds, 720p | 3 to 4 min |
| 10-scene story, 50 seconds, 720p | about 11 min |

Loading the model takes 2 to 5 minutes more, and new prompts can add 1 to 2 minutes. The L4 is slower and has not been measured.

## Connect an agent

The notebook prints this command with your own link and key:

```bash
claude mcp add --transport http studio https://YOUR-LINK.trycloudflare.com/mcp --header "Authorization: Bearer YOUR-KEY"
```

The Agents tab has the setup for other apps. For local pictures and saving videos to disk, use the command that the PC installer prints. The link changes when the Colab runtime restarts. For a permanent address, add `CLOUDFLARE_TUNNEL_TOKEN` and `CLOUDFLARE_PUBLIC_URL` as Colab secrets.

## Tips for prompts

- Describe one clear action and one camera move per shot.
- Repeat how each person looks in every scene.
- To animate a drawing without much zoom, write "the camera stays still".
- Leave out words such as "label" or "sign" if you don't want made-up lettering.

## Known limits

- People and animals can change a little, or appear twice, after a camera cut.
- The free Cloudflare link delivers streamed chat replies all at once in outside apps.
- Dubbing uses online speech and translation services, so the text is sent to them. Lip movements are not changed.
- Large chat models do not fit on a 40 GB GPU. The default, Qwen2.5-Coder-14B, does.

## Files

| File | Purpose |
|---|---|
| `LTX25_Vercel_Studio.ipynb` | The notebook. This is all you need. |
| `install.bat`, `install.sh` | Install the optional PC tools. |
| `start.bat`, `start.sh` | Start the studio on Colab from your PC. |
| `studio_src/` | The source. Edit here, then run `python studio_src/build.py`. |
| `colab_studio_launcher.py` | Built from `studio_src/`; don't edit it by hand. |
| `ltx_studio_mcp.py` | Optional MCP server for your PC: local pictures, saving videos to disk. |
| `colab_auto_deploy.py` | What `start.bat` and `start.sh` run. |
| `local_ui_preview.py` | Runs the page on your PC with a simulated GPU: `uv run --group preview local_ui_preview.py` (needs ffmpeg). |

On Windows, set `PYTHONUTF8=1` before you run the build.

## Licence

The code in this repository is under the [MIT licence](LICENSE). **The AI models have their own licences**, which also apply to you. In particular, LTX-2.5 requires a paid licence for organisations with annual revenue of $10 million or more, and it has rules about acceptable use. See [MODEL_LICENSES.md](MODEL_LICENSES.md).

## Credits

The page design is inspired by [open-higgsfield](https://github.com/TechBeme/open-higgsfield) by TechBeme. No code was taken from it. The PC tools use [colab-mcp](https://github.com/googlecolab/colab-mcp) by Google. This is an independent project, not connected to Higgsfield, TechBeme, Lightricks or Google.
