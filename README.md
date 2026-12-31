# Sammie-Roto 2
**S**egment **A**nything **M**odel with **M**atting **I**ntegrated **E**legantly

![Sammie-Roto 2 screenshot](https://github.com/user-attachments/assets/bc2c99c8-4039-49f1-94ed-65f104a83e8d)

[![GitHub Downloads](https://img.shields.io/github/downloads/Zarxrax/Sammie-Roto-2/total)](https://github.com/Zarxrax/Sammie-Roto-2/releases)
[![GitHub Code License](https://img.shields.io/github/license/Zarxrax/Sammie-Roto-2)](LICENSE)
[![Discord](https://img.shields.io/discord/1437589475369811970?label=Discord&color=blue)](https://discord.gg/jb5qrFyGFF)

## About this fork
This is a fork of [Sammie-Roto-2](https://github.com/Zarxrax/Sammie-Roto-2) by Zarxrax. This branch, `render-queue`, has everything in the development version of the original, and adds ways to select objects by text and to render many clips without watching over them:

| Feature | What it is for | What it needs |
| --- | --- | --- |
| [Find objects by text](#find-objects-by-text-optional) | Type "person, red car" and choose which of the objects found to add, instead of clicking on them | An optional install that the installer offers. Not available with AMD ROCm |
| [Refine edges](#refine-edges-optional) | Get cleaner edges with MatAnyone2 and MatAnyone-E, above all in 1080p video | The same optional install as text search. Not available with AMD ROCm |
| [Queue menu](#render-queue-optional) | Send the open project to a queue, and see how each clip is going | [RotoRenderQueue](https://github.com/c4p0/RotoRenderQueue), on Linux |
| [Shared folder](#render-queue-optional) | Send projects from several computers to one or more render machines | A folder that all of them can use. The render machines need Linux and RotoRenderQueue; the others only this fork |
| [Run without the interface](#run-without-the-interface-optional) | Render a clip from a script or another program | Nothing else, or the optional install to select by text |
| [Select points for other programs](#run-without-the-interface-optional) | Open the interface to select the objects of several clips, one after another | Nothing else |

The rest works as in the original: segmentation, matting, object removal and export. Projects are the same `.sammie` files.

**Which one do I need?** To mask one clip at a time by clicking, use the [original](https://github.com/Zarxrax/Sammie-Roto-2). To select by text, or to render many clips with RotoRenderQueue, use this fork: RotoRenderQueue does not work with the original.

**Install this fork:** the downloads in [Installation](#installation) are the original releases, without these additions. Clone this branch instead, and run its installer (`install.bat` on Windows):

```bash
git clone -b render-queue https://github.com/c4p0/Sammie-Roto-2.git
cd Sammie-Roto-2
bash install.sh
```

**Update it:** use `git pull` and then **Reinstall/Repair** in the installer, without downloading the program files. The updates of the installer and the application replace this fork with the original.

Please report problems with these additions [in RotoRenderQueue](https://github.com/c4p0/RotoRenderQueue/issues), not in the original project.

## About Sammie-Roto 2
**Please add a Github Star if you find it useful!**

Sammie-Roto 2 is an easy-to-use, cross-platform desktop application for AI assisted masking of video clips. It has 3 primary functions:
- Video Segmentation using [SAM2](https://github.com/facebookresearch/sam2)
- Video Matting using [MatAnyone](https://github.com/pq-yang/MatAnyone), [MatAnyone 2](https://github.com/pq-yang/MatAnyone2), [MatAnyone-E](https://github.com/Shuyun-Wang/MatAnyone-E), and [VideoMaMa](https://github.com/cvlab-kaist/VideoMaMa)
- Video Object Removal using [MiniMax-Remover](https://github.com/zibojia/MiniMax-Remover) and [ProPainterX](https://github.com/Zarxrax/ProPainterX)

Sammie-Roto 2 is free and open source, but runs models produced by several external projects and organizations. Some models may have restrictions on commercial usage. Please check with the relevant model provider if you have questions regarding licensing.

### Documentation and Tutorials:
## [Wiki Documentation and usage guide](https://github.com/Zarxrax/Sammie-Roto-2/wiki)

[![Quick Start Video](https://img.youtube.com/vi/Ys_pxc2mmBQ/0.jpg)](https://www.youtube.com/watch?v=Ys_pxc2mmBQ)

*This video does not cover new features and changes added since version 2.0

## Need more help? [Join the Discord](https://discord.gg/jb5qrFyGFF)!

### Installation
These are the original releases. For this fork, see [About this fork](#about-this-fork).

#### Windows:
- [Download latest version](https://github.com/Zarxrax/Sammie-Roto-2/releases/latest/download/Sammie-Roto.zip)
- Extract the zip archive to any location that doesn't restrict write permissions (don't put it in Program Files)
- Run 'install.bat' and follow the prompt.
- Run 'run_sammie.bat' to launch the software (or double click the desktop shortcut).

#### Mac
- [Download latest version](https://github.com/Zarxrax/Sammie-Roto-2/releases/latest/download/Sammie-Roto.zip)
- Unzip Sammie-Roto-2 into a folder in your home directory, e.g. ~/Sammie-Roto-2 (avoid Desktop, Documents and Downloads).
- Open a terminal and navigate to the Sammie-Roto folder that you just extracted from the zip.
- Execute the following command in the terminal: `bash install.sh` then follow the prompt.
- When it finishes, launch from the Sammie-Roto-2 icon on your Desktop, from Spotlight, or with `bash run_sammie.sh`.

#### Linux
- [Download latest version](https://github.com/Zarxrax/Sammie-Roto-2/releases/latest/download/Sammie-Roto.zip)
- Extract the zip archive.
- Open a terminal and navigate to the Sammie-Roto folder that you just extracted from the zip.
- Execute the following command in the terminal: `bash install.sh` then follow the prompt.
- To launch the program, execute `bash run_sammie.sh` in the terminal or find the shortcut in the applications menu.

### Find objects by text (optional)
Answer yes to text search and edge refinement in the installer. To add it later, run the installer again and choose Reinstall/Repair. It is not available with the AMD ROCm backend.

**Find by Text** finds objects in the current frame from a short description, such as "person, red car", and adds the ones you choose. It uses [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), which is downloaded the first time (0.9 GB).

### Refine edges (optional)
It needs the same optional install as text search. **Refine Edges**, in the Matting tab, goes over the edges of the finished mattes with [ViTMatte](https://github.com/hustvl/ViTMatte), which is downloaded the first time (0.1 GB). It works with MatAnyone2 and MatAnyone-E, and is off by default.

- With 1080p video it cleaned the edges in most of the clips tested, above all with a segmentation Shrink/Grow of 18. In 4K the difference was hard to see.
- It is slow: matting takes several times longer.
- It only changes the area around the edge, so it does not recover loose hair that the matte is missing. It can also erase thin strands that the matte had, or fill small gaps between hairs. For loose hair, VideoMaMa with a Shrink/Grow of 0 gives better results.

### Run without the interface (optional)
`python -m sammie.headless job.json` runs one clip from start to finish: it loads a video or project, selects the objects by text (or uses the points saved in the project), tracks, mattes, and exports a PNG sequence. It does not touch the session of the application. The job is described at the start of [sammie/headless.py](sammie/headless.py).

`python -m sammie.select_points job.json` opens the interface to add the points of several clips, one after another, so that other programs can use them. It has its own session too. See the start of [sammie/select_points.py](sammie/select_points.py).

### Render queue (optional)
The **Queue** menu sends projects to [RotoRenderQueue](https://github.com/c4p0/RotoRenderQueue), a separate program that renders them one after another. The first time, choose its folder and its configuration file.

- **Add to Queue** saves the current project, with its points and settings, in the input folder of the queue.
- **Start Queue** renders the projects in the background, even if you close Sammie-Roto. The clips that are already finished are skipped.
- **Queue Status** shows how each clip is going, or why the queue is waiting, and lets you stop the queue or open the output folder.

Rendering on the same computer needs Linux. On any system, **Queue Settings** can also send the projects to a shared folder, where one or more [render machines](https://github.com/c4p0/RotoRenderQueue#several-computers) take them. **Queue Status** then shows the clips of all the stations.

### Uninstall
If you want to remove the application, simply delete the Sammie-Roto folder. Shortcuts on your desktop or elsewhere can also be deleted.

### Updates
**Full Changelog can be seen under [releases](https://github.com/Zarxrax/Sammie-Roto-2/releases)**
- [11/21/2026] 2.5.1 - Better AMD support, improved installer and updates, improved duplicate frame detection, numerous fixes and enhancements.
- [10/04/2026] 2.5.0 - Adds an anime segmentation model, ProPainterX object removal, and several improvements and fixes.
- [09/05/2026] 2.4.1 - Premilinary support for AMD GPUs on Windows, some bugfixes.
- [08/22/2026] 2.4.0 - New installer/updater, additional segmentation tracking options, many small fixes and improvements.
- [04/17/2026] 2.3.3 - Several large performance optimizations, and colorspace conversions are now handled correctly.
- [04/10/2026] 2.3.2 - Improved temporal stability for VideoMaMa.
- [04/02/2026] 2.3.1 - Added a live preview during segmentation while holding the shift key.
- [03/27/2026] 2.3.0 - Added VideoMaMa model, added option to combine objects when matting, fixed major segmentation bug, and more.
- [03/08/2026] 2.2.0 - Added MatAnyone2 model.
- [01/18/2026] 2.1.1 - Rebuilt the export dialog, slightly faster application startup, bug fixes.
- [12/16/2025] 2.1.0 - Added In/Out markers. Modifying points no longer deletes tracking data. Enabled half-precision for much faster segmentation. Added EfficientTAM model.
- [11/23/2025] 2.0.0 - First stable release. Includes several new features and bugfixes. New quick-start video tutorial and [Discord server](https://discord.gg/jb5qrFyGFF).
- [10/31/2025] Release of Sammie-Roto 2 Beta.

### Acknowledgements
* [SAM 2](https://github.com/facebookresearch/sam2)
* [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
* [EfficientTAM](https://github.com/yformer/EfficientTAM)
* [MatAnyone](https://github.com/pq-yang/MatAnyone), [MatAnyone2](https://github.com/pq-yang/MatAnyone2) & [MatAnyone-E](https://github.com/Shuyun-Wang/MatAnyone-E)
* [Wan2GP](https://github.com/deepbeepmeep/Wan2GP) (for optimized MatAnyone code)
* [VideoMaMa](https://github.com/cvlab-kaist/VideoMaMa)
* [MiniMax-Remover](https://github.com/zibojia/MiniMax-Remover)
* [ProPainter](https://github.com/sczhou/ProPainter)
* Some icons by [Yusuke Kamiyamane](http://p.yusukekamiyamane.com/)
