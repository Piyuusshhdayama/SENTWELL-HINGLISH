def supportive_message(sentiment, emotion):
    if sentiment == "Uncertain":
        return ("The model could not read a clear sentiment from this text, so it is not showing a label. "
                "Adding a little more context (what happened, how you feel) may help. This is only a "
                "text-based estimate and not an assessment of you.")
    if sentiment == "Negative":
        return ("It sounds like this may be a difficult moment. Take one small step at a time, "
                "and consider talking with someone you trust. This is only a text-based estimate.")
    if sentiment == "Neutral":
        return ("Thanks for sharing. If there is more context behind this, you can add it for a "
                "more useful text-level analysis.")
    return ("Glad to see a positive note! Keep acknowledging your progress and the effort you put in.")
