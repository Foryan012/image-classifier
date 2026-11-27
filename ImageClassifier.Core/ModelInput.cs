using System;

namespace ImageClassifier.Core;

public class ModelInput
{
    public string ImagePath { get; set; } = string.Empty;
    public string Label     { get; set; } = string.Empty;
    public byte[] Image     { get; set; } = Array.Empty<byte>();
}