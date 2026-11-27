using System;
using System.IO;
using Microsoft.ML;

namespace ImageClassifier.Core;

public class ImagePredictionService : IDisposable
{
    private readonly MLContext _mlContext;
    private readonly ITransformer _model;
    private readonly PredictionEngine<ModelInput, ModelOutput> _predictionEngine;

    public ImagePredictionService(string modelPath)
    {
        if (!File.Exists(modelPath))
            throw new FileNotFoundException("Файл модели не найден", modelPath);

        _mlContext = new MLContext();
        _model     = _mlContext.Model.Load(modelPath, out _);
        _predictionEngine = _mlContext.Model
            .CreatePredictionEngine<ModelInput, ModelOutput>(_model);
    }

    public ModelOutput Predict(string imagePath)
    {
        if (!File.Exists(imagePath))
            throw new FileNotFoundException("Изображение не найдено", imagePath);

        var input = new ModelInput
        {
            ImagePath = imagePath,
            Label     = "food"
        };
        return _predictionEngine.Predict(input);
    }

    public void Dispose() => _predictionEngine.Dispose();
}