using System;

namespace ImageClassifier.Core;

public class ModelOutput
{
    public string  PredictedLabelText { get; set; } = string.Empty;
    public float[] Score              { get; set; } = Array.Empty<float>();
}