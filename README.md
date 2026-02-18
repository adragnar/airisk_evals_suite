# Setup
To initialize repo:

1) clone the repo
2) cd into repo
3) Install the uv package manner, and run command "uv sync" in command line
4) copy .env file with personal api keys

## On Using this as a Shared Software Object
We'll need to discuss whether we want this to be a shared software object or a one-off tool for each of us to run experiments individually. Until then I will disable pushing to this repository. If you'd like to have your own version of this repo on GitHub, the best thing would be to fork it instead.

# How to Use 
See the documents in the /docs folder for a detailed description of how the codebase works. As a quickstart guide: 

1. Run the file experiments/test_config.sh on the command line. The shell script takes one argument - the name of the experiment that will be used in the folder name. Info about where the resulting logs will be stored is in the .sh script. Also, the parameters of the experiment are all defined in the .sh script. 
