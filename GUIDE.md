# Install and use guide

You need a Google account and a Colab GPU (A100 or L4). These GPUs normally need paid Colab compute units.

## 1. Install

1. [**Open the notebook in Colab**](https://colab.research.google.com/github/bizshift/collab-openhighs/blob/main/LTX25_Vercel_Studio.ipynb) and sign in.
2. Choose **Runtime > Change runtime type > A100** (fastest) or **L4**.
3. Choose **Runtime > Run all**.
4. When the link appears under the Launch cell, press **Open the studio**.

The first start takes longest, because it downloads the video model.

> **Keep your link private.** It contains your access key, and anyone who has it can use your GPU.

## 2. Make your first video

1. In the **Studio** tab, choose **Clip**.
2. Describe one shot, for example: *A red fox walks through fresh snow at dawn, breath visible in the cold air.*
3. Set the length, shape and resolution with the buttons under the text.
4. Press **Generate**. The video appears in the gallery when it is ready.
5. Open the video and press **Download**.

To animate your own picture, press the picture button next to the text first.

## 3. Do more

| I want to | How |
|---|---|
| Make a longer film | Choose **Film** and add segments, up to about 100 seconds |
| Change camera angle during the film | In the length settings, set **Between segments** to **Film edit** |
| Turn a script into a film | Paste it with `SCENE 1`, `SCENE 2` headings. Each scene becomes its own shot |
| Continue a video | Open it, say what happens next, then press **Extend** |
| Make a picture | Choose **Image** |
| Dub a video | Open it and press **Dub**, then choose a language |
| Make a voice-over | **Voice** tab > **Create speech** |
| Chat or write code | **Chat** tab. The model loads on your first message |
| Share one video | Open it and press **Copy share link**. This does not share your key |

**Better results:** use one action and one camera move per shot, and repeat how each person looks in every scene.

## 4. Connect an AI agent (optional)

1. Open the **Agents** tab.
2. Copy the setup for Claude Code, Cursor or another app.
3. Ask for what you want, for example: *"Make a 5-second video of a lighthouse in a storm."*

## 5. Start it from your PC (optional)

1. [Download the ZIP](https://github.com/bizshift/collab-openhighs/archive/refs/heads/main.zip) and unpack it.
2. **Windows:** double-click `install.bat` once, then `start.bat`.
   **Mac or Linux:** run `sh install.sh` once, then `sh start.sh`.
3. Colab opens in your browser. Allow the local connection if it asks, then choose the GPU.
4. When it is ready, your studio link is in `studio_url.txt`.

## 6. When you finish

1. **Download the videos you want to keep.** Colab deletes everything when the runtime ends.
2. Choose **Runtime > Disconnect and delete runtime**, so you stop using compute units.

Next time, choose **Run all** again. You will get a new link.

## If something goes wrong

| Problem | What to do |
|---|---|
| "No GPU" | Choose an A100 or L4 in **Change runtime type**, then **Run all** |
| The link does not open | Use the newest link under the notebook's **Live status** cell |
| It asks for an access key | Open the full link from the notebook, or paste the key shown under the Launch cell |
| A video failed | Press **Retry**. Press **Log** to see why |
| The disk is full | **System** tab > **Clear unfinished downloads** |
| A chat model does not load | Use the default, **Qwen2.5-Coder-14B** |

Still stuck? Choose **System > Download logs** and [open an issue](https://github.com/bizshift/collab-openhighs/issues). Check the log for private details first.
