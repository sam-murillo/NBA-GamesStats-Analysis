import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

st.set_page_config(page_title="What Wins NBA Games?", layout="wide")


st.title("What Wins NBA Games?")

# Every stat column except win and the date
STATS = ["teamScore", "opponentScore", "threePointersMade", "threePointersAttempted",
         "turnovers", "assistPercentage", "assistToTurnoverRatio", "reboundPercentage",
         "pointsOffTurnovers", "percentPoints3Point", "percentPointsOffTurnovers",
         "threePointersPercentage"]

# Extra columns used by the final-project models
ID_COLS = ["gameId", "teamId", "teamCity", "teamName"]
EXTRA_STATS = ["freeThrowsMade", "freeThrowsAttempted", "foulsPersonal"]

# Game types to keep (check exact spelling with df["gameType"].value_counts())
GAME_TYPES = ["Regular Season", "Playoffs"]

# Seasons whose game-type labels are mostly missing in the source data
INCOMPLETE_SEASONS = [2000, 2021]


def nba_season(dates):
    """Season = the year it started (2015 means 2015-16).
    Aug 1 cutoff, except 2020: the bubble Finals ran to Oct 11, 2020,
    so games before Nov 15, 2020 stay in the 2019-20 season."""
    dt = pd.to_datetime(dates)
    after_cutoff = (dt.dt.month >= 8) & ~((dt.dt.year == 2020) & (dt < "2020-11-15"))
    return np.where(after_cutoff, dt.dt.year, dt.dt.year - 1)


def season_label(season):
    return season.astype(str) + "-" + ((season + 1) % 100).astype(str).str.zfill(2)


@st.cache_data
def load_data():
    # slimmed, compressed copy of TeamStatisticsExtended.csv (see README)
    #df = pd.read_csv("nba_games.csv.gz")
    df = pd.read_csv("TeamStatisticsExtended.csv")
    df2 = df[["win"] + STATS + ID_COLS + EXTRA_STATS + ["gameDateTimeEst", "gameType"]].copy()

    # converting game dates to NBA seasons
    df2["season"] = nba_season(df2["gameDateTimeEst"])
    df2.drop(columns=["gameDateTimeEst"], inplace=True)

    # data-quality check: game-type labels in the problem seasons
    quality = (df2[df2["season"].isin([2000, 2021, 2024])]
               .groupby("season")["gameType"].value_counts(dropna=False)
               .rename("count").reset_index())

    # keep only regular season and playoff games
    df2 = df2[df2["gameType"].isin(GAME_TYPES)].copy()

    # grouping seasons into eras (10 seasons each)
    df2["era"] = pd.cut(df2["season"],
                        bins=[1995, 2005, 2015, 2026],
                        labels=["1996–97 to 2005–06",
                                "2006–07 to 2015–16",
                                "2016–17 to present"])

    df2["win"] = df2["win"].astype(int)
    df2["result"] = df2["win"].map({1: "Win", 0: "Loss"})
    return df2, quality


# ---------- Final project: point margin model ----------
MARGIN_FEATURES = ["threePointersAttempted", "threePointersPercentage", "assistPercentage",
                   "reboundPercentage", "turnovers", "pointsOffTurnovers"]
MARGIN_PCT = ["threePointersPercentage", "assistPercentage", "reboundPercentage"]


@st.cache_data
def fit_margin_model(_data):
    # remove the 4 games with a recorded score of 0 (data errors)
    g = _data[(_data["teamScore"] > 0) & (_data["opponentScore"] > 0)].copy()
    g["margin"] = g["teamScore"] - g["opponentScore"]

    # each game appears twice with mirrored margins: keep one random team per game
    g = g.sample(frac=1, random_state=3).drop_duplicates("gameId")
    m = g[MARGIN_FEATURES + ["margin"]].dropna().copy()
    m[MARGIN_PCT] = m[MARGIN_PCT] * 100   # per percentage point

    train, test = train_test_split(m, test_size=0.2, random_state=3)
    ols = sm.OLS(train["margin"], sm.add_constant(train[MARGIN_FEATURES])).fit()
    pred = ols.predict(sm.add_constant(test[MARGIN_FEATURES]))

    # standardized coefficients: points of margin per 1 SD of each stat
    z = (train[MARGIN_FEATURES] - train[MARGIN_FEATURES].mean()) / train[MARGIN_FEATURES].std()
    std_coef = sm.OLS(train["margin"], sm.add_constant(z)).fit().params.drop("const")
    std_df = std_coef.sort_values().reset_index().set_axis(["Stat", "Standardized coefficient"], axis=1)

    coefs = pd.DataFrame({"Points of margin per unit": ols.params.drop("const"),
                          "p-value": ols.pvalues.drop("const")})
    metrics = {"games": len(m), "train_r2": ols.rsquared,
               "test_r2": r2_score(test["margin"], pred),
               "test_rmse": np.sqrt(mean_squared_error(test["margin"], pred))}
    return std_df, coefs, metrics


# ---------- Final project: team-season data ----------
SEASON_FEATURES = ["rebound_share", "turnovers", "three_pct", "assist_pct", "pct_pts_from_3"]
SEASON_PCT = ["rebound_share", "three_pct", "assist_pct", "pct_pts_from_3"]
STYLE_FEATURES = ["three_pct", "pct_pts_from_3", "assist_pct", "rebound_share", "turnovers"]
PCS = ["PC1", "PC2", "PC3", "PC4"]
DEFAULT_SPLIT = 2016   # train: seasons before 2016-17; test: 2016-17 onward


@st.cache_data
def build_team_season(_data):
    reg = _data[(_data["gameType"] == "Regular Season") &
                (_data["teamScore"] > 0) & (_data["opponentScore"] > 0)].copy()

    reg["fullName"] = reg["teamCity"] + " " + reg["teamName"]

    ts = (reg.groupby(["season", "teamId"])
          .agg(team=("fullName", "last"),
               win_pct=("win", "mean"),
               threes_made=("threePointersMade", "sum"),
               threes_att=("threePointersAttempted", "sum"),
               points=("teamScore", "sum"),
               assist_pct=("assistPercentage", "mean"),
               rebound_share=("reboundPercentage", "mean"),
               turnovers=("turnovers", "mean"))
          .reset_index())

    # shooting stats from season totals, not averages of per-game percentages
    ts["three_pct"] = ts["threes_made"] / ts["threes_att"]
    ts["pct_pts_from_3"] = 3 * ts["threes_made"] / ts["points"]
    ts = ts.drop(columns=["threes_made", "threes_att", "points"])
    ts["season_label"] = season_label(ts["season"])

    return ts[~ts["season"].isin(INCOMPLETE_SEASONS)].reset_index(drop=True)


def prep_season(ts, relative, split):
    d = ts.dropna(subset=SEASON_FEATURES + ["win_pct"]).copy()
    d[SEASON_PCT] = d[SEASON_PCT] * 100
    if relative:
        # each stat relative to that season's league average
        d[SEASON_FEATURES] = d[SEASON_FEATURES] - d.groupby("season")[SEASON_FEATURES].transform("mean")
    return d[d["season"] < split], d[d["season"] >= split]   # chronological split


@st.cache_data
def fit_season_model(_ts, split):
    train, test = prep_season(_ts, relative=True, split=split)
    ols = sm.OLS(train["win_pct"], sm.add_constant(train[SEASON_FEATURES])).fit()
    pred = ols.predict(sm.add_constant(test[SEASON_FEATURES]))

    ci = ols.conf_int()
    table = pd.DataFrame({"coef": ols.params, "std err": ols.bse, "t": ols.tvalues,
                          "P>|t|": ols.pvalues, "[0.025": ci[0], "0.975]": ci[1]})
    table["added wins per unit (×82)"] = table["coef"] * 82
    table.loc["const", "added wins per unit (×82)"] = np.nan

    # same model with raw stats, to show why league-relative stats are needed
    tr_raw, te_raw = prep_season(_ts, relative=False, split=split)
    raw = sm.OLS(tr_raw["win_pct"], sm.add_constant(tr_raw[SEASON_FEATURES])).fit()
    p_raw = raw.predict(sm.add_constant(te_raw[SEASON_FEATURES]))

    def rmse_wins(y, p):
        return np.sqrt(mean_squared_error(y, p)) * 82

    base = np.full(len(test), 0.5)
    comparison = pd.DataFrame({
        "Test R²": [r2_score(te_raw["win_pct"], p_raw), r2_score(test["win_pct"], pred),
                    r2_score(test["win_pct"], base)],
        "Test RMSE (wins)": [rmse_wins(te_raw["win_pct"], p_raw), rmse_wins(test["win_pct"], pred),
                             rmse_wins(test["win_pct"], base)],
    }, index=["Raw stats", "Relative to league average", "Baseline (every team .500)"])

    metrics = {"r2": ols.rsquared, "adj_r2": ols.rsquared_adj,
               "n_train": len(train), "n_test": len(test)}
    test_out = test.assign(predicted=pred, residual=test["win_pct"] - pred)
    return table, comparison, metrics, test_out


@st.cache_data
def run_pca(_ts):
    d = _ts.dropna(subset=STYLE_FEATURES).copy()

    # stats relative to each season's league average, then standardized
    rel = d[STYLE_FEATURES] - d.groupby("season")[STYLE_FEATURES].transform("mean")
    scaled = StandardScaler().fit_transform(rel)

    pca = PCA(n_components=4).fit(scaled)
    scores = pd.DataFrame(pca.transform(scaled), columns=PCS, index=d.index)

    pca_table = pd.DataFrame(pca.components_, columns=STYLE_FEATURES, index=PCS)
    pca_table.insert(0, "variance_explained", pca.explained_variance_ratio_)
    pca_table["corr_with_win_pct"] = scores.corrwith(d["win_pct"])
    scores[["team", "season_label", "win_pct"]] = d[["team", "season_label", "win_pct"]]
    return pca_table, scores


df2, quality = load_data()

# ---------- Sidebar: season filter ----------
st.sidebar.header("Filters")
min_season, max_season = int(df2["season"].min()), int(df2["season"].max())
season_range = st.sidebar.slider("Seasons (by starting year)", min_season, max_season,
                                 (min_season, max_season))
filtered = df2[df2["season"].between(season_range[0], season_range[1])]
st.sidebar.write(f"{len(filtered):,} games selected")
st.sidebar.caption("The season filter applies to the first four tabs. "
                   "The model tabs always use all seasons.")

# ---------- Intro ----------
st.markdown("""
this app is for anyone interested in the NBA to explore how different statistics matter in games and seasons and can affect team success
""")
st.markdown("**Main question**")
st.markdown("""
This app answers questions about what statistics matter in the NBA and what can be used to predict game and season success for teams
""")

with st.expander("How to use this app"):
    st.markdown("""
    - **Sidebar:** pick a range of seasons. This filters the first four tabs only.
    - **Wins vs. Losses:** average stats in wins compared with losses, and the full distribution of any stat.
    - **Stat Relationships:** correlation heatmap of chosen stats, and a scatter of any two stats.
    - **How the Game Has Changed:** a stat's season-by-season average, and comparisons across three eras.
    - **Playoffs vs. Regular Season:** how stats, and their relationship with winning, differ in the playoffs.
    - **Point Margin:** a regression of point margin on game stats.
    - **Season Model:** a model of team win % from season stats. Use the slider to change which seasons are held out for testing.
    - **PCA:** the main dimensions of team playing style. Pick any two components to plot.
    - **About:** data source, data decisions, limitations and AI-use disclosure.
    """)

with st.expander("About the data"):
    st.markdown("""
    - **Source:** `TeamStatisticsExtended.csv` from the Kaggle dataset *Historical NBA Data and Player Box Scores*, 1996–97 through 2025–26.
    - **One row in the raw data** is one team's stats in one game, so each game appears twice (once per team).
    - **Views used in the app:**
        - *Tabs 1–4:* team-games (regular season and playoffs).
        - *Point Margin:* one row per game (one team chosen at random).
        - *Season Model and PCA:* one row per team-season (regular-season averages).
    - **Key variables:** win, team and opponent score, three-pointers made/attempted/percentage, share of points from threes, turnovers, assist percentage, rebound percentage, points off turnovers.
    """)

# ---------- Tabs ----------
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(
    ["Wins vs. Losses", "Stat Relationships", "How the Game Has Changed",
     "Playoffs vs. Regular Season", "Point Margin", "Season Model", "PCA", "About"])

# ---------- Tab 1: What influences winning? ----------
with tab1:
    st.header("Wins vs. Losses")
    st.write("Average of each stat in wins compared to losses.")

    comparison = filtered.groupby("result")[STATS].mean().T
    comparison["Difference"] = comparison["Win"] - comparison["Loss"]
    st.dataframe(comparison.round(3), use_container_width=True)

    stat = st.selectbox("See the full distribution of a stat", STATS)
    fig_box = px.box(filtered, x="result", y=stat, color="result")
    st.plotly_chart(fig_box, use_container_width=True)

# ---------- Tab 2: How are stats correlated? ----------
with tab2:
    st.header("How Stats Relate to Each Other")

    chosen = st.multiselect("Stats to include", STATS, default=STATS)
    if len(chosen) >= 2:
        corr = filtered[chosen + ["win"]].corr()
        fig_heat = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                             zmin=-1, zmax=1, aspect="auto")
        st.plotly_chart(fig_heat, use_container_width=True)
    else:
        st.info("Pick at least two stats.")

    col1, col2 = st.columns(2)
    x_stat = col1.selectbox("X axis", STATS, index=STATS.index("threePointersAttempted"))
    y_stat = col2.selectbox("Y axis", STATS, index=STATS.index("threePointersPercentage"))

    sample = filtered.sample(min(5000, len(filtered)), random_state=42)
    fig_scatter = px.scatter(sample, x=x_stat, y=y_stat, color="result", opacity=0.4)
    st.plotly_chart(fig_scatter, use_container_width=True)

# ---------- Tab 3: How has the game changed? ----------
with tab3:
    st.header("How the Game Has Changed")

    trend_stat = st.selectbox("Stat to track over time", STATS,
                              index=STATS.index("threePointersAttempted"))
    yearly = filtered.groupby("season")[trend_stat].mean().reset_index()
    fig_trend = px.line(yearly, x="season", y=trend_stat, markers=True)
    for boundary in [2005.5, 2015.5]:
        fig_trend.add_vline(x=boundary, line_dash="dash", line_color="gray")
    st.plotly_chart(fig_trend, use_container_width=True)

    era_stat = st.selectbox("Stat to compare across eras", STATS,
                            index=STATS.index("threePointersPercentage"))
    era_comp = (filtered.groupby(["era", "result"], observed=True)[era_stat]
                .mean().reset_index())
    fig_era = px.bar(era_comp, x="era", y=era_stat, color="result", barmode="group")
    st.plotly_chart(fig_era, use_container_width=True)

# ---------- Tab 4: Playoffs vs. regular season ----------
with tab4:
    st.header("Playoffs vs. Regular Season")

    rs = filtered[filtered["gameType"] == "Regular Season"]
    po = filtered[filtered["gameType"] == "Playoffs"]

    c1, c2 = st.columns(2)
    c1.metric("Regular season games", f"{len(rs):,}")
    c2.metric("Playoff games", f"{len(po):,}")

    if len(po) == 0 or len(rs) == 0:
        st.warning("The selected seasons need both regular season and playoff games.")
    else:
        # Part 1: are the stats themselves different?
        st.subheader("Are the stats different in the playoffs?")
        rows = []
        for s in STATS:
            rs_mean, po_mean = rs[s].mean(), po[s].mean()
            rows.append({
                "Stat": s,
                "Regular Season": rs_mean,
                "Playoffs": po_mean,
                "% Difference": (po_mean - rs_mean) / rs_mean * 100
            })
        type_comp = pd.DataFrame(rows).set_index("Stat")
        st.dataframe(type_comp.round(3), use_container_width=True)

        playoff_stat = st.selectbox("Compare a stat's distribution", STATS,
                                    index=STATS.index("teamScore"))

        # seaborn box plot
        fig_sns, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(data=filtered, x="gameType", y=playoff_stat, order=GAME_TYPES,
                    hue="gameType", palette="Set2", legend=False, ax=ax)
        ax.set_title(f"{playoff_stat}: Regular Season vs. Playoffs")
        ax.set_xlabel("")
        st.pyplot(fig_sns)
        plt.close(fig_sns)

        # Part 2: does what wins change in the playoffs?
        st.subheader("Does what wins change in the playoffs?")
        st.write("Correlation of each stat with winning, by game type.")
        win_corr = pd.DataFrame({
            "Regular Season": rs[STATS].corrwith(rs["win"]),
            "Playoffs": po[STATS].corrwith(po["win"]),
        })
        win_corr = win_corr.reset_index().rename(columns={"index": "Stat"})
        win_corr_long = win_corr.melt(id_vars="Stat", var_name="Game Type",
                                      value_name="Correlation with Winning")
        fig_wc = px.bar(win_corr_long, x="Correlation with Winning", y="Stat",
                        color="Game Type", barmode="group", orientation="h",
                        height=600)
        st.plotly_chart(fig_wc, use_container_width=True)

        # Part 3: heatmap of stat relationships
        st.subheader("How stats relate to each other in the playoffs")
        heat_stats = st.multiselect("Stats for the playoff heatmap", STATS,
                                    default=STATS, key="playoff_heat_stats")
        view = st.radio("Show", ["Playoffs", "Regular Season",
                                 "Difference (Playoffs − Regular Season)"],
                        horizontal=True)

        if len(heat_stats) >= 2:
            cols = heat_stats + ["win"]
            po_corr = po[cols].corr()
            rs_corr = rs[cols].corr()

            if view == "Playoffs":
                matrix, limit = po_corr, 1
            elif view == "Regular Season":
                matrix, limit = rs_corr, 1
            else:
                matrix = po_corr - rs_corr
                limit = matrix.abs().max().max()

            fig_po_heat = px.imshow(matrix, text_auto=".2f",
                                    color_continuous_scale="RdBu_r",
                                    zmin=-limit, zmax=limit, aspect="auto")
            st.plotly_chart(fig_po_heat, use_container_width=True)
        else:
            st.info("Pick at least two stats.")

# ---------- Tab 5: Point margin ----------
with tab5:
    st.header("Point Margin Analysis")
    st.write("Linear regression of point margin (team score − opponent score) on box-score "
             "stats from the same game. One randomly chosen team per game, so each game "
             "counts once. Scores are not used as predictors.")

    std_coef, margin_coefs, mm = fit_margin_model(df2)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Games used", f"{mm['games']:,}")
    c2.metric("Train R²", f"{mm['train_r2']:.3f}")
    c3.metric("Test R²", f"{mm['test_r2']:.3f}")
    c4.metric("Test RMSE", f"{mm['test_rmse']:.1f} pts")

    fig_std = px.bar(std_coef, x="Standardized coefficient", y="Stat", orientation="h",
                     title="Points of margin per 1 SD increase in each stat")
    fig_std.add_vline(x=0, line_color="black")
    st.plotly_chart(fig_std, use_container_width=True)

    st.dataframe(margin_coefs.round(3), use_container_width=True)
    st.caption("Percentage stats are per 1 percentage point. This explains margin from "
               "same-game stats; it is not a pre-game prediction.")

    st.markdown("**Takeaway**")
    st.markdown("""
Rebound percentage, points off turnovers, and three point percentage contribute most positeively to margin of victory
""")

# ---------- Tab 6: Season model ----------
with tab6:
    st.header("Season Data Analysis")
    st.write("One row per team-season (regular season averages). Each stat is measured "
             "relative to that season's league average, and the model predicts season win %.")

    split = st.slider("First test season (train on seasons before it)", 2006, 2022, DEFAULT_SPLIT)
    table, comp, sm_metrics, test_out = fit_season_model(build_team_season(df2), split)
    rel_row = comp.loc["Relative to league average"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train R²", f"{sm_metrics['r2']:.3f}")
    c2.metric("Test R²", f"{rel_row['Test R²']:.2f}")
    c3.metric("Test RMSE", f"{rel_row['Test RMSE (wins)']:.1f} wins")
    c4.metric("Baseline RMSE (all .500)",
              f"{comp.loc['Baseline (every team .500)', 'Test RMSE (wins)']:.1f} wins")

    st.markdown("**coef × units above average × 82 = added wins**")
    st.dataframe(table.round(4), use_container_width=True)

    st.markdown(f"**Chronological split:** trained on {sm_metrics['n_train']} team-seasons before "
                f"{split}-{(split + 1) % 100:02d} and tested on {sm_metrics['n_test']} from "
                f"{split}-{(split + 1) % 100:02d} onward, rather than a random split, to avoid "
                "leakage from future data.")

    st.subheader("Why stats are measured relative to the league")
    st.dataframe(comp.round(3), use_container_width=True)
    st.caption("Raw stats drift with the era (more threes, fewer turnovers), so a model trained "
               "on older seasons misjudges modern teams. Comparing each team to its own season "
               "fixes this.")

    st.markdown("**Takeaway**")
    st.markdown("""
The season model shows that rebound share, turnovers, and 3 point percentage are all associated with season success and can help to predict it. Assist percentage and percent of points from 3 are not as helpful.
""")

    fig_ts = px.scatter(test_out, x="predicted", y="win_pct", hover_data=["season_label", "team"],
                        labels={"predicted": "Predicted win %", "win_pct": "Actual win %"},
                        title=f"Predicted vs. actual win % (test seasons {split}+)")
    fig_ts.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color="red"))
    st.plotly_chart(fig_ts, use_container_width=True)

    st.subheader("Biggest over- and under-performers")
    misses = pd.concat([test_out.nlargest(5, "residual"), test_out.nsmallest(5, "residual")])
    st.dataframe(misses[["season_label", "team", "win_pct", "predicted", "residual"]].round(3),
                 use_container_width=True, hide_index=True)
    st.caption("Positive residual: won more than their stats predicted. Negative: won less.")

# ---------- Tab 7: PCA ----------
with tab7:
    st.header("PCA Results")
    st.write("PCA on five season stats, each measured relative to that season's league "
             "average and standardized. Win % is not used to build the components.")
    st.markdown("""
    - **PC1:** shooting a lot of 3 pointers and making a lot of 3 pointers while limiting turnovers
    - **PC2:** passing the ball around while also having more turnovers
    - **PC3:** rebounding the ball more than the other team
    - **PC4:** a mix of turnovers, points from 3 and fewer assists that is negatively correlated with winning
    """)

    pca_table, scores = run_pca(build_team_season(df2))
    st.dataframe(pca_table.round(2), use_container_width=True)
    st.caption("Middle columns are loadings (weights): how much each stat counts toward each "
               "component. Together the four components explain about 91% of the variation.")

    col_a, col_b = st.columns(2)
    x_pc = col_a.selectbox("X axis", PCS, index=0)
    y_pc = col_b.selectbox("Y axis", PCS, index=2)
    fig_pca = px.scatter(scores, x=x_pc, y=y_pc, color="win_pct",
                         color_continuous_scale="RdBu", hover_data=["season_label", "team"],
                         title="Team-seasons colored by win %")
    st.plotly_chart(fig_pca, use_container_width=True)

    st.markdown("**Takeaway**")
    st.markdown("""
PC1: shooting a lot of 3 pointers and making a lot of 3 pointers while limiting turnovers. 
PC2: passing the ball around while also having more turnovers 
PC3: Rebounding the ball more than the other team
PC4: A mix of turnovers, points from 3 and less assists that is negatively correlated with winning
""")

# ---------- Tab 8: About ----------
with tab8:
    st.header("About This Project")

    st.subheader("Data Source")
    st.markdown("""
    My data was sourced from the Kaggle dataset at this link: https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores/data . This app uses `TeamStatisticsExtended.csv`, which contains team statistics for each NBA game from 1996 onward.
    """)

    st.subheader("Data Quality Issues")
    st.markdown("""
    Converting game-by-game data into season-by-season data with lockouts and the NBA bubble. Dropped a couple of seasons due to problematic labeling of gameType; a future improvement would be going back and remedying this.
    """)
    st.dataframe(quality, use_container_width=True, hide_index=True)

    st.subheader("Limitations")
    st.markdown("""
Findings are much more general trends than hard rules, there will always be lots of exceptions to the trends (for example a team that shoots 3 pointers poorly but makes up for it with good defense). Next steps I would apply would be trying to improve the models so outliers become less and less extreme and the model can better account for the real style of the NBA
""")

    st.subheader("AI-Use Disclosure")
    st.markdown("""
I used AI to debug Python code, research Python code, write some Python code, to write the code of the Streamlit application, and for grammar and formatting checks. A representative prompt for debugging is "what does this error message mean, here is the code I tried to run". A representative prompt for researching code is "what parameters does the seaborn KDE plot take". A representative prompt for writing Python code is " write code to sum a team's game stats over the season and save them as team stats in a new data frame". A representative prompt for writing the Streamlit application is "Make a heatmap comparing the Pearson correlation of the features in this data frame, and add it as a tab in the Streamlit application". The model I used was Claude Opus 5.5.

To check the outputs of AI, I read through it to understand what it was doing, and then checked the output and restarted the notebook to ensure the code did what it was expected to do. I rejected outputs that unnecessarily complicated the code, and corrected outputs if they were not what I intended. My own contribution to the final project was the creative decisions to be made, the statistics and areas to analyze, and the direction to take the project extension.

Streamlit prompt rough guideline: "Hello, I would like help building a streamlit application for a school project. I am not familiar with streamlit so I will need a lot of help with coding, but I want the ideas to be my own and for you to help me to write and understand the code. My project is exploring NBA game by game data to see what influences winning and how different statistics are correlated. I have the data set, sourced from Kaggle, in ____ file with ____ as my parameters of interest. It is currently running locally on Jupyter lab, but eventually it will need to be deployed."

I also provided it with relevant code from my analysis, for example: " this is how i got the years out of the date time, which we will need for our app #converting date time to year for later analysis df2["year"] = df2["gameDateTimeEst"].astype(str).str[:4].astype(int) df2.drop(columns=["gameDateTimeEst"], inplace=True) "

These two types of prompts and the prompt above can be used to have AI assist you in making your own streamlit application for your own projects :)
""")
