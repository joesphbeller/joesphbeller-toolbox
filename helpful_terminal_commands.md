# HELPFUL TERMINAL COMMANDS
These have been in my Mac's notes basically since my undergraduate, so I figured I could store them in a better place.

**NOTE:** `'$word'` --> ALWAYS indicating input, where `word` is a short describer of what you should put here instead of `'$word'`

---

## wsl user login

```bash
wsl -u $username
```

## Convert .avi to .mp4 with conserving frame rate and resolution

```bash
ffmpeg -i "$input_file" -c:v libx264 -c:a aac -strict experimental -r ntsc -vf "scale=iw:ih" "$output_file"
```

## Reading out contents of file while file updates (good for log files while software is running)

```bash
tail -f file.out
```

## Mounting a network in terminal (linux/bash/zsh)

```bash
sudo mount -t drvfs '$network location' $dir_to_mount
```

## Remote mounting on Windows

In powershell:

```powershell
net use Z: $server_name
```
Z: can be any partion label (ie. Y: or X:. or Q: for all I care)

In wsl after:

```bash
sudo mount -t drvfs $server_name $dir_name
```

Then, when opening a folder, just enter `Z:` into search bar (in VSCode this is how I do it)

## Running docker with mounting to a local repo:

```bash
docker run -it -v $dir_to_mount --name myRivet -p 8888:8888 $docker_image
```

## Combining pdfs

### BETTER OPTION FOR COMBINING PDFS as of 2026-06: Use `pdfunite` instead of `convert`
```bash
pdfunite $file1.pdf $file2.pdf $combined.pdf
``` 

Old option which had worked for me:
```bash
convert -density 300 $file1.pdf $file2.pdf -quality 100 $combined.pdf
```

## List available accounts on cluster that you have access to (in SLURM)

```bash
sacctmgr list association -p
```

## Moving N most recent files added to pwd to a subdirectory

```bash
mv $(ls -t | head -n 4) ./$subdirectory_location/
```

## Update Github credentials (when token expires)
https://github.com/orgs/community/discussions/55852
```
git credential-osxkeychain erase host=github.com protocol=https
```

## Dark mode in jupyter notebook/interactive python (paste at top cell)
```python
DARK_MODE = True
if DARK_MODE:
    plt.style.use("dark_background")
    plt.rcParams["figure.facecolor"] = "#000000"
    plt.rcParams["axes.facecolor"] = "#000000"
    plt.rcParams["savefig.facecolor"] = "#000000"
else:
    plt.style.use("default")
    plt.rcParams.update(plt.rcParamsDefault)
```

## Showing an image in RStudio

```r
library(plotly)
library(EBImage)
plot_ly(type="image", z = sarcoma@images$slice1.008um@image*255)
```

## Making an osx-arm64 native env
```bash
CONDA_SUBDIR=osx-arm64 conda create -n native numpy -c conda-forge
conda activate native 
conda config --env --set subdir osx-arm64
```

## Turning a conda env into a kernel which you can use with interactive python (ipy)
```bash
# replace $env_name with the name of your conda env, and $display_name with the name you want to see in the kernel list
python -m ipykernel install --user --name=$env_name --display-name="$display_name"
```

## Display a message on the monitor (windows cmd)
```cmd
# this is helpful when you ssh and want to let users on the monitor know you are running scripts
msg * "Your message here"
```
