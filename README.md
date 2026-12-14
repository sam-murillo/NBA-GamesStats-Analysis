# What Wins NBA Games?

An analysis of NBA team statistics from 1996–97 through 2025–26, with an interactive Streamlit app.

**Live app:** https://nba-gamesstats-analysis.streamlit.app/

---

## Project Purpose

The purpose of this project is addressing curiosity about what stats matter in an NBA game and season and lead to the team winning or losing. My intended audience is NBA and sports fans. The data I am using is a dataset from Kaggle that was scraped from the NBA's website of their official data. The main analytical goal of the project is to show what aspects of the game have a statistical impact on the outcome of games and seasons and to show how different actions affect success. In my app, a user should explore and compare how different actions and stats affect the outcomes of games, seasons, and the success of the team. One important limit of boundary of the project is that the play style of the game of basketball changes over time so there may not be universal strengths but better strategies in the different time periods. Another important limit is that the game of basketball is more complex than any of the models I made to attempt to understand it.

---

## Project Stages

**Midterm (exploratory analysis):** comparisons of stats in wins vs. losses, correlations between stats, how the game has changed over time, and playoffs vs. regular season.

**Final project (modeling):**
1. **Point margin model:** linear regression of point margin on same-game stats, using one randomly chosen team per game, with standardized coefficients to compare stats.
2. **Season model:** team-season averages with each stat measured relative to that season's league average; linear regression of win %, with features added in order of significance and the final model chosen by BIC; chronological train/test split (trained on seasons before 2016–17, tested on 2016–17 onward) compared against a .500 baseline and a raw-stats model.
3. **PCA:** principal component analysis of five standardized, league-relative season stats, with each component's correlation with win %.

---

## Data

**Source:** Kaggle, *Historical NBA Data and Player Box Scores*. Within the Kaggle, I am specifically using the "TeamStatisticsExtended.csv". Link: https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores/data

`TeamStatisticsExtended.csv` is included in this repository, so no separate download is needed. To get it yourself, download it from the Kaggle link above and place it in the same folder as `app.py` and `Analysis.ipynb`.

**Observation unit:** one row in the raw data is one team's statistics in one game, so every game appears twice (once per team). The analysis uses three views of the data:

| View | One row is | Used in |
|---|---|---|
| Team-game | one team in one game | Exploratory analysis (app tabs 1–4) |
| Game | one game (one team chosen at random) | Point margin model |
| Team-season | one team's regular-season averages | Season model, PCA |

**Data preparation decisions:**
- Kept regular-season and playoff games only (preseason, All-Star and other game types removed).
- Assigned games to NBA seasons by date, accounting for the lockout seasons (1998–99, 2011–12) and the 2020 NBA bubble, whose Finals ended in October 2020.
- Removed 4 games with a recorded score of 0 (data errors).
- Excluded 2000–01 and 2021–22 from the team-season analysis because most of their games are missing a game-type label in the source data.
- Rows with a missing rebound percentage are dropped from the models that use it.

---

## Setup Instructions

Download the analysis notebook and the dataset to your computer and run it in Jupyter lab. To see the streamlit, visit the link above.

---

## Key Limitations

Findings are much more general trends than hard rules, there will always be lots of exceptions to the trends (for example a team that shoots 3 pointers poorly but makes up for it with good defense). The NBA is a very complex game and there are a near infinite amount of variables to possibly try to account for, and this project has barely scratched the surface of that.

---

## AI-Use Disclosure

I used AI to debug Python code, research Python code, write some Python code, to write the code of the Streamlit application, and for grammar and formatting checks. A representative prompt for debugging is "what does this error message mean, here is the code I tried to run". A representative prompt for researching code is "what parameters does the seaborn KDE plot take". A representative prompt for writing Python code is " write code to sum a team's game stats over the season and save them as team stats in a new data frame".  A representative prompt for writing the Streamlit application is "Make a heatmap comparing the Pearson correlation of the features in this data frame, and add it as a tab in the Streamlit application". The model I used was Claude Opus 5.5.

To check the outputs of AI, I read through it to understand what it was doing, and then checked the output and restarted the notebook to ensure the code did what it was expected to do. I rejected outputs that unnecessarily complicated the code, and corrected outputs if they were not what I intended. My own contribution to the final project was the creative decisions to be made, the statistics and areas to analyze, and the direction to take the project extension.

Streamlit prompt rough guideline: "Hello, I would like help building a streamlit application for a school project. I am not familiar with streamlit so I will need a lot of help with coding, but I want the ideas to be my own and for you to help me to write and understand the code. My project is exploring NBA game by game data to see what influences winning and how different statistics are correlated. I have the data set, sourced from Kaggle, in ____ file with ____ as my parameters of interest. It is currently running locally on Jupyter lab, but eventually it will need to be deployed."

I also provided it with relevant code from my analysis, for example: " this is how i got the years out of the date time, which we will need for our app #converting date time to year for later analysis df2["year"] = df2["gameDateTimeEst"].astype(str).str[:4].astype(int) df2.drop(columns=["gameDateTimeEst"], inplace=True) "

These two types of prompts and the prompt above can be used to have AI assist you in making your own streamlit application for your own projects :)
