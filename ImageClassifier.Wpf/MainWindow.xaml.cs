using System;
using System.IO;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Media.Imaging;
using ImageClassifier.Core;
using Microsoft.Win32;

namespace ImageClassifier.Wpf;

public partial class MainWindow : Window
{
    private readonly ImagePredictionService _predictionService;

    public MainWindow()
    {
        InitializeComponent();

        var modelPath = Path.Combine(AppContext.BaseDirectory, "imageClassifier.zip");
        _predictionService = new ImagePredictionService(modelPath);
    }

    private async void OnSelectImage_Click(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog
        {
            Filter = "Изображения (*.jpg;*.jpeg;*.png)|*.jpg;*.jpeg;*.png|Все файлы (*.*)|*.*"
        };

        if (dialog.ShowDialog() != true)
            return;

        var fileName = dialog.FileName;

        try
        {
            var bitmap = new BitmapImage();
            bitmap.BeginInit();
            bitmap.UriSource   = new Uri(fileName, UriKind.Absolute);
            bitmap.CacheOption = BitmapCacheOption.OnLoad;
            bitmap.EndInit();

            PreviewImage.Source      = bitmap;
            ResultText.Text          = "Анализ…";
            BusyIndicator.Visibility = Visibility.Visible;
            SelectButton.IsEnabled   = false;

            var prediction = await Task.Run(() => _predictionService.Predict(fileName));

            ResultText.Text = $"Модель думает, что это: {prediction.PredictedLabelText}";
        }
        catch (Exception ex)
        {
            ResultText.Text = $"Ошибка: {ex.Message}";
        }
        finally
        {
            BusyIndicator.Visibility = Visibility.Collapsed;
            SelectButton.IsEnabled   = true;
        }
    }
}