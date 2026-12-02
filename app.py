import yfinance as yf
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from datetime import datetime
from modules.sentiment import analyze_sentiment
from modules.data_loader import fetch_stock_data
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Stock Intelligence System",
    page_icon="📈",
    layout="wide"
)


# ==========================================
# CUSTOM HEADER
# ==========================================

st.title("📈 AI-Powered Stock Market Intelligence System")

st.markdown("""
### Intelligent Stock Analysis & Prediction Platform

Explore financial markets using Machine Learning,
Deep Learning, Technical Analysis and Generative AI.
""")

st.divider()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Stock Analysis",
        "ML Predictions",
        "Market Sentiment",
        "Model Evaluation",
        "AI Assistant"
    ]
)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.subheader("System Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("ML Models", "2", "Available")
    col2.metric("Analysis Modules", "6")
    col3.metric("Platform", "Active")

    st.info(
        "Welcome to your AI-Powered Stock Market Intelligence System. "
        "Choose a module from the sidebar to get started."
    )

    st.subheader("Platform Capabilities")

    st.markdown("""
    - Historical stock price analysis
    - Technical indicators: SMA, RSI and MACD
    - Machine Learning stock-price estimation
    - Financial news sentiment analysis
    - Model performance evaluation
    - AI financial assistant (integration coming soon)
    """)


# ==========================================
# STOCK ANALYSIS
# ==========================================

elif page == "Stock Analysis":

    st.subheader("Stock Analysis")

    col1, col2 = st.columns(2)

    with col1:
        symbol = st.text_input("Enter Stock Symbol", value="AAPL", key="analysis_symbol")

    with col2:
        market = st.selectbox(
            "Select Stock Market",
            [
                "US",
                "Indian Stock Market (NSE)",
                "Indian Stock Market (BSE)"
            ],
            key="analysis_market"
        )

    if st.button("Analyze Stock", type="primary"):

        if not symbol.strip():
            st.warning("Please enter a valid stock symbol.")
        else:
            try:
                with st.spinner("Fetching stock market data..."):
                    df, ticker = fetch_stock_data(
                        symbol.strip(),
                        market,
                        period="5y"
                    )

                if df is None or df.empty or "Close" not in df.columns:
                    st.error(
                        "Unable to fetch stock data. Check the stock symbol, "
                        "market selection or internet connection."
                    )
                else:
                    df = df.copy()
                    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
                    df = df.dropna(subset=["Close"])

                    if df.empty:
                        st.error("No valid closing-price data was returned.")
                    else:
                        currency = "$" if market == "US" else "₹"
                        latest_price = float(df["Close"].iloc[-1])

                        st.success(f"Stock data loaded successfully: {ticker}")

                        st.metric(
                            "Latest Closing Price",
                            f"{currency}{latest_price:,.2f}"
                        )

                        st.caption(f"Historical data for {ticker}")

                        # Historical price chart
                        st.subheader("Historical Stock Performance")

                        stock_fig = go.Figure()
                        stock_fig.add_trace(
                            go.Scatter(
                                x=df.index,
                                y=df["Close"],
                                mode="lines",
                                name="Closing Price"
                            )
                        )
                        stock_fig.update_layout(
                            template="plotly_dark",
                            title="Stock Closing Price History",
                            xaxis_title="Date",
                            yaxis_title=f"Price ({currency})",
                            hovermode="x unified"
                        )
                        st.plotly_chart(stock_fig, use_container_width=True)

                        # Historical data table
                        st.subheader("Historical Stock Data")
                        st.dataframe(df.tail(10), use_container_width=True)

                        # Technical indicators
                        st.divider()
                        st.subheader("Technical Indicators")

                        analysis_df = df.copy()

                        analysis_df["SMA 20"] = (
                            analysis_df["Close"].rolling(window=20).mean()
                        )
                        analysis_df["SMA 50"] = (
                            analysis_df["Close"].rolling(window=50).mean()
                        )

                        # RSI
                        delta = analysis_df["Close"].diff()
                        gain = delta.clip(lower=0)
                        loss = -delta.clip(upper=0)

                        avg_gain = gain.ewm(
                            alpha=1 / 14,
                            min_periods=14,
                            adjust=False
                        ).mean()

                        avg_loss = loss.ewm(
                            alpha=1 / 14,
                            min_periods=14,
                            adjust=False
                        ).mean()

                        rs = avg_gain / avg_loss.replace(0, np.nan)
                        analysis_df["RSI"] = 100 - (100 / (1 + rs))
                        analysis_df.loc[
                            (avg_loss == 0) & (avg_gain > 0), "RSI"
                        ] = 100
                        analysis_df.loc[
                            (avg_loss == 0) & (avg_gain == 0), "RSI"
                        ] = 50

                        # MACD
                        ema12 = analysis_df["Close"].ewm(
                            span=12, adjust=False
                        ).mean()
                        ema26 = analysis_df["Close"].ewm(
                            span=26, adjust=False
                        ).mean()

                        analysis_df["MACD"] = ema12 - ema26
                        analysis_df["Signal"] = (
                            analysis_df["MACD"]
                            .ewm(span=9, adjust=False)
                            .mean()
                        )

                        latest = analysis_df.iloc[-1]
                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "SMA 20",
                            f"{latest['SMA 20']:.2f}"
                            if pd.notna(latest["SMA 20"]) else "N/A"
                        )
                        col2.metric(
                            "SMA 50",
                            f"{latest['SMA 50']:.2f}"
                            if pd.notna(latest["SMA 50"]) else "N/A"
                        )
                        col3.metric(
                            "RSI (14)",
                            f"{latest['RSI']:.2f}"
                            if pd.notna(latest["RSI"]) else "N/A"
                        )

                        # Moving average chart
                        st.subheader("Moving Average Analysis")

                        ma_fig = go.Figure()
                        ma_fig.add_trace(go.Scatter(
                            x=analysis_df.index,
                            y=analysis_df["Close"],
                            name="Closing Price"
                        ))
                        ma_fig.add_trace(go.Scatter(
                            x=analysis_df.index,
                            y=analysis_df["SMA 20"],
                            name="SMA 20"
                        ))
                        ma_fig.add_trace(go.Scatter(
                            x=analysis_df.index,
                            y=analysis_df["SMA 50"],
                            name="SMA 50"
                        ))
                        ma_fig.update_layout(
                            template="plotly_dark",
                            title="Moving Average Analysis",
                            xaxis_title="Date",
                            yaxis_title=f"Price ({currency})"
                        )
                        st.plotly_chart(ma_fig, use_container_width=True)

                        # RSI chart
                        st.subheader("RSI Analysis")

                        rsi_fig = go.Figure()
                        rsi_fig.add_trace(go.Scatter(
                            x=analysis_df.index,
                            y=analysis_df["RSI"],
                            name="RSI",
                            line=dict(color="cyan")
                        ))
                        rsi_fig.add_hline(
                            y=70,
                            line_dash="dash",
                            annotation_text="Overbought"
                        )
                        rsi_fig.add_hline(
                            y=30,
                            line_dash="dash",
                            annotation_text="Oversold"
                        )
                        rsi_fig.update_layout(
                            template="plotly_dark",
                            title="Relative Strength Index",
                            yaxis_title="RSI Value",
                            yaxis_range=[0, 100]
                        )
                        st.plotly_chart(rsi_fig, use_container_width=True)

                        # MACD chart
                        st.subheader("MACD Analysis")

                        macd_fig = go.Figure()
                        macd_fig.add_trace(go.Scatter(
                            x=analysis_df.index,
                            y=analysis_df["MACD"],
                            name="MACD"
                        ))
                        macd_fig.add_trace(go.Scatter(
                            x=analysis_df.index,
                            y=analysis_df["Signal"],
                            name="Signal"
                        ))
                        macd_fig.update_layout(
                            template="plotly_dark",
                            title="MACD Analysis",
                            xaxis_title="Date",
                            yaxis_title="MACD Value"
                        )
                        st.plotly_chart(macd_fig, use_container_width=True)

                        st.success(
                            "Stock analysis and technical indicators completed!"
                        )

            except Exception as e:
                st.error(f"Stock analysis error: {e}")


# ==========================================
# MACHINE LEARNING PREDICTIONS
# ==========================================

elif page == "ML Predictions":

    st.subheader("Machine Learning Stock Prediction")
    st.write("Estimate the next trading day's closing price using Machine Learning.")

    symbol = st.text_input("Enter Stock Symbol", value="AAPL", key="ml_symbol")

    market = st.selectbox(
        "Select Market",
        ["US", "Indian Stock Market (NSE)", "Indian Stock Market (BSE)"],
        key="ml_market"
    )

    model_name = st.selectbox(
        "Select ML Model",
        ["Linear Regression", "Random Forest"],
        key="ml_model"
    )

    if st.button("Generate Prediction", type="primary"):

        if not symbol.strip():
            st.warning("Please enter a stock symbol.")
        else:
            try:
                with st.spinner("Training model and generating prediction..."):
                    df, ticker = fetch_stock_data(
                        symbol.strip(),
                        market,
                        period="5y"
                    )

                if df is None or df.empty or len(df) < 60 or "Close" not in df.columns:
                    st.error("Insufficient stock data or unable to fetch data.")
                else:
                    data = df[["Close"]].copy()
                    data["Close"] = pd.to_numeric(data["Close"], errors="coerce")
                    data = data.dropna()

                    for lag in range(1, 6):
                        data[f"Lag_{lag}"] = data["Close"].shift(lag)

                    data = data.dropna()

                    if len(data) < 30:
                        st.error("Not enough usable data to train the model.")
                    else:
                        X = data.drop(columns=["Close"])
                        y = data["Close"]

                        split = int(len(data) * 0.8)
                        X_train, X_test = X.iloc[:split], X.iloc[split:]
                        y_train, y_test = y.iloc[:split], y.iloc[split:]

                        if len(X_test) == 0:
                            st.error("Not enough test data for model evaluation.")
                        else:
                            if model_name == "Linear Regression":
                                model = LinearRegression()
                            else:
                                model = RandomForestRegressor(
                                    n_estimators=100,
                                    random_state=42
                                )

                            model.fit(X_train, y_train)
                            predictions = model.predict(X_test)

                            mae = mean_absolute_error(y_test, predictions)
                            mse = mean_squared_error(y_test, predictions)
                            rmse = np.sqrt(mse)
                            r2 = r2_score(y_test, predictions) if len(y_test) > 1 else float("nan")

                            latest_features = X.iloc[[-1]]
                            predicted_price = float(model.predict(latest_features)[0])

                            currency = "$" if market == "US" else "₹"

                            st.success(f"Prediction generated for {ticker}")

                            col1, col2, col3 = st.columns(3)
                            col1.metric(
                                "Latest Closing Price",
                                f"{currency}{float(y.iloc[-1]):,.2f}"
                            )
                            col2.metric(
                                "Next-Day Estimated Price",
                                f"{currency}{predicted_price:,.2f}"
                            )
                            col3.metric("Model Used", model_name)

                            st.subheader("Model Evaluation")
                            c1, c2, c3 = st.columns(3)
                            c1.metric("MAE", f"{mae:.3f}")
                            c2.metric("RMSE", f"{rmse:.3f}")
                            c3.metric("R² Score", f"{r2:.3f}" if pd.notna(r2) else "N/A")

                            st.subheader("Actual vs Predicted Prices")

                            prediction_fig = go.Figure()
                            prediction_fig.add_trace(go.Scatter(
                                x=y_test.index,
                                y=y_test,
                                name="Actual Price"
                            ))
                            prediction_fig.add_trace(go.Scatter(
                                x=y_test.index,
                                y=predictions,
                                name="Predicted Price"
                            ))
                            prediction_fig.update_layout(
                                template="plotly_dark",
                                title="Stock Price Prediction",
                                xaxis_title="Date",
                                yaxis_title=f"Stock Price ({currency})"
                            )
                            st.plotly_chart(
                                prediction_fig,
                                use_container_width=True
                            )

                            st.warning(
                                "Educational prediction only. This is not financial advice."
                            )

            except Exception as e:
                st.error(f"Prediction error: {e}")


# ==========================================
# MARKET SENTIMENT ANALYSIS
# ==========================================

# ==========================================
# MARKET SENTIMENT - LIVE FINANCIAL NEWS
# ==========================================

elif page == "Market Sentiment":

    st.subheader("📊 Live Market Sentiment Analysis")

    st.write(
        "Fetch the latest financial news and automatically "
        "analyze market sentiment using VADER."
    )

    col1, col2 = st.columns(2)

    with col1:
        symbol = st.text_input(
            "Enter Stock Symbol",
            value="AAPL",
            key="sentiment_symbol"
        )

    with col2:
        market = st.selectbox(
            "Select Stock Market",
            [
                "US",
                "Indian Stock Market (NSE)",
                "Indian Stock Market (BSE)"
            ],
            key="sentiment_market"
        )

    if st.button("Fetch Latest News & Analyze", type="primary"):

        if not symbol.strip():
            st.warning("Please enter a stock symbol.")

        else:

            with st.spinner("Fetching latest financial news..."):

                try:
                    # Get the correct Yahoo Finance ticker
                    df, ticker = fetch_stock_data(
                        symbol,
                        market,
                        period="1mo"
                    )

                    if not ticker:
                        st.error("Unable to identify stock ticker.")

                    else:
                        # Fetch latest financial news
                        stock = yf.Ticker(ticker)
                        articles = stock.get_news(count=10)

                        if not articles:
                            st.warning(
                                "No recent news found for this stock."
                            )

                        else:

                            results = []

                            # Analyze every news article
                            for article in articles:

                                content = article.get("content", {})

                                if not content:
                                    continue

                                headline = content.get(
                                    "title", "No headline available"
                                )

                                summary = content.get(
                                    "summary", ""
                                )

                                publisher = content.get(
                                    "provider", {}
                                )

                                if isinstance(publisher, dict):
                                    publisher = publisher.get(
                                        "displayName", "Unknown"
                                    )

                                pub_date = content.get("pubDate")

                                article_url = content.get(
                                    "canonicalUrl", {}
                                )

                                if isinstance(article_url, dict):
                                    article_url = article_url.get(
                                        "url", ""
                                    )

                                # Analyze headline and summary
                                text_to_analyze = (
                                    headline + " " + summary
                                )

                                result = analyze_sentiment(
                                    text_to_analyze
                                )

                                results.append({
                                    "headline": headline,
                                    "summary": summary,
                                    "publisher": publisher,
                                    "date": pub_date,
                                    "url": article_url,
                                    "sentiment": result["sentiment"],
                                    "positive": result["positive"],
                                    "negative": result["negative"],
                                    "neutral": result["neutral"],
                                    "compound": result["compound_score"]
                                })

                            if results:

                                st.success(
                                    f"Successfully analyzed "
                                    f"{len(results)} news articles "
                                    f"for {ticker}."
                                )

                                # Calculate overall sentiment
                                avg_positive = np.mean([
                                    r["positive"] for r in results
                                ])

                                avg_negative = np.mean([
                                    r["negative"] for r in results
                                ])

                                avg_neutral = np.mean([
                                    r["neutral"] for r in results
                                ])

                                avg_compound = np.mean([
                                    r["compound"] for r in results
                                ])

                                if avg_compound >= 0.05:
                                    overall = "Positive"
                                elif avg_compound <= -0.05:
                                    overall = "Negative"
                                else:
                                    overall = "Neutral"

                                # Overall sentiment
                                st.subheader(
                                    "Overall Market Sentiment"
                                )

                                st.success(
                                    f"Overall Sentiment: {overall}"
                                )

                                c1, c2, c3 = st.columns(3)

                                c1.metric(
                                    "Positive",
                                    f"{avg_positive:.2%}"
                                )

                                c2.metric(
                                    "Negative",
                                    f"{avg_negative:.2%}"
                                )

                                c3.metric(
                                    "Neutral",
                                    f"{avg_neutral:.2%}"
                                )

                                st.metric(
                                    "Average Compound Score",
                                    f"{avg_compound:.4f}"
                                )

                                # Individual news analysis
                                st.divider()

                                st.subheader(
                                    "Latest Financial News"
                                )

                                for i, item in enumerate(results, 1):

                                    with st.expander(
                                        f"{i}. {item['headline']}"
                                    ):

                                        st.write(
                                            "**Publisher:**",
                                            item["publisher"]
                                        )

                                        if item["date"]:
                                            try:
                                                date = datetime.fromtimestamp(
                                                    item["date"]
                                                )
                                                st.write(
                                                    "**Published:**",
                                                    date.strftime(
                                                        "%d %B %Y, %H:%M"
                                                    )
                                                )
                                            except (ValueError, TypeError, OSError):
                                                pass

                                        if item["summary"]:
                                            st.write(item["summary"])

                                        st.write(
                                            "**Sentiment:**",
                                            item["sentiment"]
                                        )

                                        st.write(
                                            f"**Compound Score:** "
                                            f"{item['compound']:.4f}"
                                        )

                                        if item["url"]:
                                            st.markdown(
                                                f"[Read Full Article]({item['url']})"
                                            )

                                st.info(
                                    "Sentiment is calculated from "
                                    "news headlines and summaries "
                                    "using the VADER algorithm."
                                )

                            else:
                                st.warning(
                                    "No readable news articles found."
                                )

                except Exception as e:
                    st.error(f"News fetching error: {e}")

    # Manual sentiment analysis
    st.divider()

    st.subheader("Manual News Sentiment Analysis")

    news_text = st.text_area(
        "Enter Financial News",
        placeholder="Enter financial news or market headlines..."
    )

    if st.button("Analyze Entered News"):

        if news_text.strip():

            result = analyze_sentiment(news_text)

            st.success(
                f"Sentiment: {result['sentiment']}"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Positive",
                f"{result['positive']:.2%}"
            )

            c2.metric(
                "Negative",
                f"{result['negative']:.2%}"
            )

            c3.metric(
                "Neutral",
                f"{result['neutral']:.2%}"
            )

            st.metric(
                "Compound Score",
                f"{result['compound_score']:.4f}"
            )

        else:
            st.warning("Please enter some news text.")


# ==========================================
# MODEL EVALUATION
# ==========================================

# ==========================================
# MODEL EVALUATION
# ==========================================

elif page == "Model Evaluation":

    st.subheader("📊 Model Evaluation & Comparison")

    st.write(
        "Compare Linear Regression and Random Forest "
        "using historical stock market data."
    )

    col1, col2 = st.columns(2)

    with col1:
        eval_symbol = st.text_input(
            "Enter Stock Symbol",
            value="AAPL",
            key="eval_symbol"
        )

    with col2:
        eval_market = st.selectbox(
            "Select Stock Market",
            [
                "US",
                "Indian Stock Market (NSE)",
                "Indian Stock Market (BSE)"
            ],
            key="eval_market"
        )

    if st.button("Evaluate Models", type="primary"):

        try:
            with st.spinner("Training and evaluating models..."):

                df, ticker = fetch_stock_data(
                    eval_symbol,
                    eval_market,
                    period="5y"
                )

                if df is None or len(df) < 60:
                    st.error("Insufficient stock data.")
                    st.stop()

                # Prepare dataset
                data = df[["Close"]].dropna().copy()

                for lag in range(1, 6):
                    data[f"Lag_{lag}"] = (
                        data["Close"].shift(lag)
                    )

                data.dropna(inplace=True)

                X = data.drop(columns=["Close"])
                y = data["Close"]

                # Chronological train-test split
                split = int(len(data) * 0.8)

                X_train = X.iloc[:split]
                X_test = X.iloc[split:]

                y_train = y.iloc[:split]
                y_test = y.iloc[split:]

                # Initialize models
                models = {
                    "Linear Regression": LinearRegression(),
                    "Random Forest": RandomForestRegressor(
                        n_estimators=100,
                        random_state=42
                    )
                }

                results = {}
                predictions_dict = {}

                # Train and evaluate both models
                for name, model in models.items():

                    model.fit(X_train, y_train)

                    predictions = model.predict(X_test)

                    mae = mean_absolute_error(
                        y_test, predictions
                    )

                    mse = mean_squared_error(
                        y_test, predictions
                    )

                    rmse = np.sqrt(mse)

                    r2 = r2_score(
                        y_test, predictions
                    )

                    results[name] = {
                        "MAE": mae,
                        "MSE": mse,
                        "RMSE": rmse,
                        "R2 Score": r2
                    }

                    predictions_dict[name] = predictions

            # Display results
            st.success(
                f"Both models evaluated successfully for {ticker}!"
            )

            st.divider()

            st.subheader("Model Performance Comparison")

            comparison_df = pd.DataFrame(results).T

            st.dataframe(
                comparison_df.style.format("{:.4f}"),
                use_container_width=True
            )

            # Identify best model using RMSE
            best_model = min(
                results,
                key=lambda name: results[name]["RMSE"]
            )

            st.subheader("Best Performing Model")

            st.success(
                f"{best_model} performed better "
                "based on the lowest RMSE."
            )

            # Metrics
            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Best MAE",
                f"{results[best_model]['MAE']:.4f}"
            )

            col2.metric(
                "Best RMSE",
                f"{results[best_model]['RMSE']:.4f}"
            )

            col3.metric(
                "Best R² Score",
                f"{results[best_model]['R2 Score']:.4f}"
            )

            # Model comparison chart
            st.divider()

            st.subheader("Error Comparison")

            error_fig = go.Figure()

            for metric in ["MAE", "RMSE"]:
                error_fig.add_trace(
                    go.Bar(
                        x=list(results.keys()),
                        y=[
                            results[name][metric]
                            for name in results
                        ],
                        name=metric
                    )
                )

            error_fig.update_layout(
                template="plotly_dark",
                barmode="group",
                title="MAE and RMSE Comparison",
                xaxis_title="ML Models",
                yaxis_title="Error Value"
            )

            st.plotly_chart(
                error_fig,
                use_container_width=True
            )

            # Actual vs predicted chart
            st.subheader("Actual vs Predicted Prices")

            prediction_fig = go.Figure()

            prediction_fig.add_trace(
                go.Scatter(
                    x=y_test.index,
                    y=y_test,
                    name="Actual Price",
                    mode="lines"
                )
            )

            for name, predictions in predictions_dict.items():

                prediction_fig.add_trace(
                    go.Scatter(
                        x=y_test.index,
                        y=predictions,
                        name=name,
                        mode="lines"
                    )
                )

            prediction_fig.update_layout(
                template="plotly_dark",
                title="Model Prediction Comparison",
                xaxis_title="Date",
                yaxis_title="Stock Price",
                hovermode="x unified"
            )

            st.plotly_chart(
                prediction_fig,
                use_container_width=True
            )

            st.info(
                "Evaluation uses an 80/20 chronological "
                "train-test split. Results are historical "
                "model comparisons, not guaranteed future performance."
            )

        except Exception as e:
            st.error(f"Model evaluation error: {e}")


# ==========================================
# AI ASSISTANT
# ==========================================

# ==========================================
# AI ASSISTANT
# ==========================================

elif page == "AI Assistant":

    st.subheader("🤖 AI Market Assistant")

    st.write(
        "Your smart assistant for understanding "
        "stock markets, technical indicators and "
        "machine learning predictions."
    )

    st.info(
        "Ask questions about stocks, RSI, SMA, MACD, "
        "market sentiment or risk management."
    )

    question = st.text_area(
        "Enter your question",
        placeholder="Example: What is RSI and how does it work?",
        key="assistant_question"
    )

    if st.button("Get Answer", type="primary"):

        if question.strip():

            q = question.lower()

            # Market knowledge database
            if any(word in q for word in ["hello", "hi", "hey"]):
                answer = (
                    "Hello! Welcome to the AI Market Assistant. "
                    "I can help you understand stock markets, "
                    "technical indicators and ML predictions."
                )

            elif "rsi" in q:
                answer = (
                    "RSI (Relative Strength Index) is a momentum "
                    "indicator used to measure price movements. "
                    "It ranges from 0 to 100. Generally, RSI above "
                    "70 indicates an overbought condition, while "
                    "RSI below 30 indicates an oversold condition."
                )

            elif "sma" in q or "moving average" in q:
                answer = (
                    "SMA (Simple Moving Average) calculates the "
                    "average closing price over a selected period. "
                    "SMA 20 represents the average of the last "
                    "20 trading sessions, while SMA 50 represents "
                    "the average of 50 sessions."
                )

            elif "macd" in q:
                answer = (
                    "MACD (Moving Average Convergence Divergence) "
                    "is a trend-following momentum indicator. "
                    "It uses two exponential moving averages, "
                    "usually 12 and 26 periods, and a signal line "
                    "of 9 periods to identify potential trend changes."
                )

            elif any(word in q for word in ["prediction", "forecast", "machine learning"]):
                answer = (
                    "Our project uses Linear Regression and "
                    "Random Forest algorithms to estimate stock "
                    "prices using historical closing prices and "
                    "lag features. These predictions are estimates "
                    "and cannot guarantee future market movements."
                )

            elif any(word in q for word in ["sentiment", "news", "positive", "negative"]):
                answer = (
                    "Market Sentiment Analysis uses financial news "
                    "to estimate whether market sentiment is "
                    "Positive, Negative or Neutral. Our project "
                    "uses VADER sentiment analysis to calculate "
                    "sentiment scores."
                )

            elif any(word in q for word in ["risk", "loss", "safe"]):
                answer = (
                    "Stock market investments involve risk. "
                    "Research companies, understand market "
                    "conditions, diversify investments and avoid "
                    "making decisions based only on predictions."
                )

            elif any(word in q for word in ["diversification", "diversify"]):
                answer = (
                    "Diversification means spreading investments "
                    "across different assets or sectors to reduce "
                    "exposure to the performance of a single "
                    "investment."
                )

            elif "stock market" in q or "share market" in q:
                answer = (
                    "The stock market is a platform where shares "
                    "of publicly listed companies are bought and "
                    "sold. Stock prices fluctuate based on supply, "
                    "demand, company performance and market conditions."
                )

            elif "linear regression" in q:
                answer = (
                    "Linear Regression is a supervised machine "
                    "learning algorithm that models the relationship "
                    "between input variables and a numerical output. "
                    "Our project uses it for stock price estimation."
                )

            elif "random forest" in q:
                answer = (
                    "Random Forest is an ensemble machine learning "
                    "algorithm that combines multiple decision trees "
                    "to produce predictions. It can model complex "
                    "relationships in historical stock data."
                )

            else:
                answer = (
                    "I'm currently trained with predefined "
                    "stock market knowledge. Try asking about "
                    "RSI, SMA, MACD, stock market predictions, "
                    "market sentiment or risk management."
                )

            st.subheader("Assistant Response")

            st.success(answer)

        else:
            st.warning("Please enter a question first.")

    st.divider()

    st.caption(
        "Educational AI Assistant | "
        "Responses are for learning purposes only. "
        "Not Financial Advice."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Educational University Project | "
    "AI-Powered Stock Market Intelligence System | "
    "Not Financial Advice"
)
