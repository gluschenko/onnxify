using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Onnxify.TorchSharp;
using TorchSharp;
using static TorchSharp.torch;
using TorchTensor = TorchSharp.torch.Tensor;

namespace Onnxify.Tests;

public sealed class TorchModuleFineTuningTests
{
    [Fact]
    public void FineTuneMobileNetV2TorchModule_UpdatesWeights()
    {
        FineTuneRealMobileNetTorchModule("mobilenetv2-12.onnx", exportTrainedWeights: false);
    }

    [Fact]
    public void FineTuneMobileNet14TorchModule_UpdatesWeightsAndExportsTrainedModel()
    {
        FineTuneRealMobileNetTorchModule("mobilenet_v2_1.4_224.onnx", exportTrainedWeights: true);
    }

    private static void FineTuneRealMobileNetTorchModule(
        string modelFileName,
        bool exportTrainedWeights
    )
    {
        var sourcePath = Path.Combine(
            AppContext.BaseDirectory,
            "Assets",
            modelFileName
        );
        Assert.True(File.Exists(sourcePath), $"Missing MobileNet fixture '{sourcePath}'.");

        var model = OnnxModel.FromFile(
            sourcePath,
            new OnnxModelBaseOptions
            {
                NodeTypeResolutionStrategy = NodeTypeResolutionStrategy.PreserveUntyped,
            }
        );
        var input = Assert.IsType<OnnxTensorType>(Assert.Single(model.Graph.Inputs).Type);
        var output = Assert.IsType<OnnxTensorType>(Assert.Single(model.Graph.Outputs).Type);
        Assert.Equal(typeof(float), input.Type);
        Assert.Equal(typeof(float), output.Type);

        var inputShape = GetConcreteShape(input);
        var outputShape = GetConcreteShape(output);
        Assert.Equal(2, outputShape.Length);
        var inputValues = Enumerable.Range(0, GetElementCount(inputShape))
            .Select(static index => (float)(Math.Sin(index * 0.017) * 0.75))
            .ToArray();
        var inputValue = model.Graph.Inputs.Single();
        var outputValue = model.Graph.Outputs.Single();
        var tempRoot = Path.Combine(
            Path.GetTempPath(),
            "TorchModuleFineTuning",
            Guid.NewGuid().ToString("N")
        );
        Directory.CreateDirectory(tempRoot);

        try
        {
            var generatedModelPath = Path.Combine(tempRoot, modelFileName);
            model.Save(generatedModelPath, overwrite: true);
            using var imported = DeepImportExportParity.CompileAndLoadTorchModule(
                tempRoot,
                generatedModelPath,
                model
            );

            using var torchInput = torch.tensor(
                inputValues,
                inputShape,
                dtype: ScalarType.Float32
            );
            using var targets = torch.tensor(new long[] { 0L }, dtype: ScalarType.Int64);
            imported.Eval();
            using var initialOutput = imported.Forward(
                new Dictionary<string, TorchTensor>
                {
                    [inputValue.Name] = torchInput,
                }
            )[outputValue.Name];
            using var initialDetached = initialOutput.detach();
            using var initialCpu = initialDetached.cpu();
            var initialValues = initialCpu.data<float>().ToArray();

            imported.Train();
            using (var optimizer = torch.optim.AdamW(
                imported.Parameters(),
                lr: 0.0001,
                weight_decay: 0.01
            ))
            {
                optimizer.zero_grad();
                using var prediction = imported.Forward(
                    new Dictionary<string, TorchTensor>
                    {
                        [inputValue.Name] = torchInput,
                    }
                )[outputValue.Name];
                using var loss = torch.nn.functional.cross_entropy(prediction, targets);
                Assert.True(float.IsFinite(loss.item<float>()), "MobileNet training loss must be finite.");
                loss.backward();
                optimizer.step();
            }

            imported.Eval();
            using var trainedOutput = imported.Forward(
                new Dictionary<string, TorchTensor>
                {
                    [inputValue.Name] = torchInput,
                }
            )[outputValue.Name];
            using var trainedDetached = trainedOutput.detach();
            using var trainedCpu = trainedDetached.cpu();
            var trainedValues = trainedCpu.data<float>().ToArray();
            Assert.False(initialValues.SequenceEqual(trainedValues), "Fine-tuning should update MobileNet output.");

            if (!exportTrainedWeights)
            {
                // Its generated forward contains a runtime indices helper that the current
                // TorchModule exporter cannot lower. Keep this fixture as a real training test;
                // the MobileNet 1.4 fixture below covers trained-weight export parity.
                return;
            }

            var trainedModel = imported.ExportOnnxModel(
                inputs: new Dictionary<string, OnnxTensorType>(StringComparer.Ordinal)
                {
                    [inputValue.Name] = OnnxTensorType.Create<float>(inputShape.Select(static x => (OnnxDimension)x)),
                },
                outputs: new Dictionary<string, OnnxTensorType>(StringComparer.Ordinal)
                {
                    [outputValue.Name] = OnnxTensorType.Create<float>(outputShape.Select(static x => (OnnxDimension)x)),
                },
                options: new OnnxModelCreationOptions
                {
                    Opset = 23,
                    ProducerName = "onnxify-tests",
                }
            );
            var trainedPath = Path.Combine(
                tempRoot,
                "fine-tuned.onnx"
            );
            trainedModel.Save(trainedPath, overwrite: true);

            using var session = OnnxRuntimeCompatibilityAssert.CreateSession(
                trainedPath,
                trainedModel,
                $"fine-tuned MobileNet '{modelFileName}'"
            );
            using var results = session.Run(
                [NamedOnnxValue.CreateFromTensor(
                    inputValue.Name,
                    new DenseTensor<float>(
                        inputValues,
                        inputShape.Select(static x => checked((int)x)).ToArray()
                    )
                )]
            );

            var runtimeOutput = results.Single().AsTensor<float>();
            var runtimeValues = runtimeOutput.ToArray();
            Assert.Equal(outputShape.Select(static x => checked((int)x)).ToArray(), runtimeOutput.Dimensions.ToArray());
            Assert.Equal(trainedValues.Length, runtimeValues.Length);
            for (var index = 0; index < trainedValues.Length; index++)
            {
                var tolerance = 0.001f + MathF.Abs(trainedValues[index]) * 0.0001f;
                Assert.True(
                    MathF.Abs(trainedValues[index] - runtimeValues[index]) <= tolerance,
                    $"Fine-tuned MobileNet output element {index} differs: TorchSharp={trainedValues[index]}, "
                    + $"ONNX Runtime={runtimeValues[index]}, tolerance={tolerance}."
                );
            }
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                DeepImportExportParity.DeleteTempRoot(tempRoot);
            }
        }
    }

    [Fact]
    public void FineTuneImportedLinearTorchModule_UpdatesWeightsAndExportsTrainedBehavior()
    {
        AssertFineTuneRoundTrip(
            sourceModel: CreateLinearModel(),
            inputValues: [1f, 0f, 0f, 1f, 1f, 1f, -1f, 2f],
            inputShape: [4L, 2L],
            targetValues: [2.75f, -2.25f, -0.25f, -6.25f],
            targetShape: [4L, 1L]
        );
    }

    [Fact]
    public void FineTuneImportedConv2dTorchModule_UpdatesWeightsAndExportsTrainedBehavior()
    {
        AssertFineTuneRoundTrip(
            sourceModel: CreateConvModel(),
            inputValues: [1f, 2f, -1f, 0.5f],
            inputShape: [1L, 1L, 2L, 2L],
            targetValues: [2f, 4f, -2f, 1f],
            targetShape: [1L, 1L, 2L, 2L]
        );
    }

    private static void AssertFineTuneRoundTrip(
        OnnxModel sourceModel,
        float[] inputValues,
        long[] inputShape,
        float[] targetValues,
        long[] targetShape
    )
    {
        var inputValue = sourceModel.Graph.Inputs.Single();
        var outputValue = sourceModel.Graph.Outputs.Single();
        var tempRoot = Path.Combine(
            Path.GetTempPath(),
            "TorchModuleFineTuning",
            Guid.NewGuid().ToString("N")
        );
        Directory.CreateDirectory(tempRoot);

        try
        {
            var sourcePath = Path.Combine(tempRoot, "linear.onnx");
            sourceModel.Save(sourcePath, overwrite: true);

            using var imported = DeepImportExportParity.CompileAndLoadTorchModule(
                tempRoot,
                sourcePath,
                sourceModel
            );

            using var input = torch.tensor(
                inputValues,
                inputShape,
                dtype: ScalarType.Float32
            );
            using var targets = torch.tensor(
                targetValues,
                targetShape,
                dtype: ScalarType.Float32
            );

            using var initialOutput = imported.Forward(
                new Dictionary<string, TorchTensor>
                {
                    [inputValue.Name] = input,
                }
            )[outputValue.Name];
            using var initialDetached = initialOutput.detach();
            using var initialCpu = initialDetached.cpu();
            var initialValues = initialCpu.data<float>().ToArray();
            using var initialLoss = torch.nn.functional.mse_loss(initialOutput, targets);
            var initialLossValue = initialLoss.item<float>();

            imported.Train();
            using (var optimizer = torch.optim.AdamW(
                imported.Parameters(),
                lr: 0.05,
                weight_decay: 0.01
            ))
            {
                for (var step = 0; step < 80; step++)
                {
                    optimizer.zero_grad();
                    using var prediction = imported.Forward(
                        new Dictionary<string, TorchTensor>
                        {
                            [inputValue.Name] = input,
                        }
                    )[outputValue.Name];
                    using var loss = torch.nn.functional.mse_loss(prediction, targets);
                    loss.backward();
                    optimizer.step();
                }
            }

            imported.Eval();
            using var trainedOutput = imported.Forward(
                new Dictionary<string, TorchTensor>
                {
                    [inputValue.Name] = input,
                }
            )[outputValue.Name];
            using var trainedLoss = torch.nn.functional.mse_loss(trainedOutput, targets);
            var trainedLossValue = trainedLoss.item<float>();
            using var trainedDetached = trainedOutput.detach();
            using var trainedCpu = trainedDetached.cpu();
            var trainedValues = trainedCpu.data<float>().ToArray();

            Assert.True(
                trainedLossValue < initialLossValue * 0.02f,
                $"Fine-tuning should reduce loss from {initialLossValue} to below {initialLossValue * 0.02f}, "
                + $"but reached {trainedLossValue}."
            );
            Assert.False(initialValues.SequenceEqual(trainedValues));

            var trainedModel = imported.ExportOnnxModel(
                inputs: new Dictionary<string, OnnxTensorType>(StringComparer.Ordinal)
                {
                    ["features"] = OnnxTensorType.Create<float>(inputShape.Select(static x => (OnnxDimension)x)),
                },
                outputs: new Dictionary<string, OnnxTensorType>(StringComparer.Ordinal)
                {
                    ["prediction"] = OnnxTensorType.Create<float>(targetShape.Select(static x => (OnnxDimension)x)),
                },
                options: new OnnxModelCreationOptions
                {
                    Opset = 23,
                    ProducerName = "onnxify-tests",
                }
            );
            var trainedPath = Path.Combine(
                tempRoot,
                "fine-tuned.onnx"
            );
            trainedModel.Save(trainedPath, overwrite: true);

            using var session = OnnxRuntimeCompatibilityAssert.CreateSession(
                trainedPath,
                trainedModel,
                "fine-tuned TorchModule export"
            );
            using var results = session.Run(
                [NamedOnnxValue.CreateFromTensor(
                    "features",
                    new DenseTensor<float>(
                        inputValues,
                        inputShape.Select(static x => checked((int)x)).ToArray()
                    )
                )]
            );

            var runtimeOutput = results.Single().AsTensor<float>();
            var runtimeValues = runtimeOutput.ToArray();
            Assert.Equal(targetShape.Select(static x => checked((int)x)).ToArray(), runtimeOutput.Dimensions.ToArray());
            Assert.Equal(trainedValues.Length, runtimeValues.Length);
            for (var index = 0; index < trainedValues.Length; index++)
            {
                Assert.InRange(MathF.Abs(trainedValues[index] - runtimeValues[index]), 0f, 1e-5f);
            }
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                DeepImportExportParity.DeleteTempRoot(tempRoot);
            }
        }
    }

    private static OnnxModel CreateLinearModel()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions
        {
            ProducerName = "onnxify-tests",
            IrVersion = 9,
            Opset = 22,
        });
        var features = model.Graph.AddInput("features", OnnxTensorType.Create<float>([4L, 2L]));
        var prediction = model.Graph.AddOutput("prediction", OnnxTensorType.Create<float>([4L, 1L]));
        var weight = model.Graph.AddTensor("linear.weight", [2L, 1L], [0.2f, -0.1f]);
        var bias = model.Graph.AddTensor("linear.bias", [1L], [0.05f]);

        model.Graph.Gemm(
            name: "linear",
            options: new GemmInputOutputOptions
            {
                A = features,
                B = weight,
                C = bias,
                Y = prediction,
            }
        );

        return model;
    }

    private static OnnxModel CreateConvModel()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions
        {
            ProducerName = "onnxify-tests",
            IrVersion = 9,
            Opset = 22,
        });
        var input = model.Graph.AddInput("features", OnnxTensorType.Create<float>([1L, 1L, 2L, 2L]));
        var output = model.Graph.AddOutput("prediction", OnnxTensorType.Create<float>([1L, 1L, 2L, 2L]));
        var weight = model.Graph.AddTensor("conv.weight", [1L, 1L, 1L, 1L], [0.25f]);
        var bias = model.Graph.AddTensor("conv.bias", [1L], [0.05f]);

        model.Graph.Conv(
            name: "conv",
            options: new ConvInputOutputOptions
            {
                X = input,
                W = weight,
                B = bias,
                Y = output,
                Dilations = [1L, 1L],
                Group = 1L,
                KernelShape = [1L, 1L],
                Pads = [0L, 0L, 0L, 0L],
                Strides = [1L, 1L],
            }
        );

        return model;
    }

    private static long[] GetConcreteShape(OnnxTensorType tensorType)
    {
        Assert.NotNull(tensorType.Shape);
        return tensorType.Shape.Dimensions
            .Select(static dimension => dimension.GetValue() is long value
                ? value == 0 ? 1L : value
                : 1L)
            .ToArray();
    }

    private static int GetElementCount(IEnumerable<long> shape)
    {
        return checked((int)shape.Aggregate(1L, static (count, dimension) => checked(count * dimension)));
    }
}
