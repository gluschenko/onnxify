using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Onnxify;
using Onnxify.Compiler;

namespace Onnxify.Compiler.Tests;

public sealed class OpsetCompatibilityTests
{
    [Fact]
    public void LegacyClipRejectsMismatchedOutputElementType()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 10 });
        var dimensions = new OnnxDimension[] { new OnnxDimension<long>(2) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<float>(dimensions));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>(dimensions));
        model.Graph.AddNode(new OnnxNode(
            "legacy_clip",
            "Clip",
            string.Empty,
            string.Empty,
            [new OnnxEdge(input.Name)],
            [new OnnxEdge(output.Name)],
            [new OnnxAttribute<float>("min", -1f), new OnnxAttribute<float>("max", 1f)]));

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("output element type", StringComparison.Ordinal));
    }

    [Fact]
    public void LegacyOperatorSchemasRoundTripWithoutRewritingTheirWireForm()
    {
        // Schema cases covered: Cast-23 (where `to` is still an attribute), Clip-10, Reshape-13, Shape-14,
        // and Squeeze/Unsqueeze/ReduceSum-13 (axes attribute to input).
        // Runtime fixtures: third_party/onnxruntime/onnxruntime/test/providers/cpu/tensor/squeeze_op_test.cc (SqueezeNegAxis_2),
        // unsqueeze_op_test.cc (UnsqueezeNegAxis_3), and reduction/reduction_ops_test.cc (ReduceSum_axes01).
        var cases = new[]
        {
            (OpType: "Cast", Opset: 23),
            (OpType: "Clip", Opset: 10),
            (OpType: "Reshape", Opset: 13),
            (OpType: "Shape", Opset: 14),
            (OpType: "Squeeze", Opset: 12),
            (OpType: "Unsqueeze", Opset: 12),
            (OpType: "ReduceSum", Opset: 12),
        };

        foreach (var testCase in cases)
        {
            var original = CreateLegacyModel(testCase.OpType, testCase.Opset);
            using var stream = new MemoryStream();
            original.Save(stream);
            stream.Position = 0;
            var loaded = OnnxModel.FromStream(stream, new OnnxModelBaseOptions
            {
                NodeTypeResolutionStrategy = NodeTypeResolutionStrategy.IgnoreIncompatible,
            });

            var imported = Compiler.CreateTreeFromOnnx(loaded, $"{testCase.OpType}-opset-{testCase.Opset}.onnx");
            Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
            var importedNode = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Node;
            var generatedSource = Compiler.GenerateSourceCode(imported.Value!);
            Assert.True(generatedSource.IsSuccess, FormatDiagnostics(generatedSource.Diagnostics));
            if (testCase.OpType == "Clip")
            {
                Assert.Contains(".clamp(-1f, 1f)", generatedSource.SourceCode());
            }
            else if (testCase.OpType == "Squeeze")
            {
                Assert.Contains(".squeeze(3).squeeze(1)", generatedSource.SourceCode());
            }
            else if (testCase.OpType == "Unsqueeze")
            {
                Assert.Contains(".unsqueeze(0).unsqueeze(2)", generatedSource.SourceCode());
            }

            var emitted = Compiler.GenerateOnnx(imported.Value!);
            Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
            var emittedModel = emitted.Value!;

            var inputShape = GetInputShape(testCase.OpType);
            var inputCount = checked((int)inputShape.Aggregate(1L, static (count, dimension) => count * dimension));
            var inputValues = Enumerable.Range(0, inputCount)
                .Select(static value => value - 2f)
                .ToArray();
            if (GetOutputElementType(testCase.OpType) == typeof(long))
            {
                Assert.Equal(
                    RunOnnx<long>(original, inputValues, inputShape),
                    RunOnnx<long>(emittedModel, inputValues, inputShape));
            }
            else
            {
                Assert.Equal(
                    RunOnnx<float>(original, inputValues, inputShape),
                    RunOnnx<float>(emittedModel, inputValues, inputShape));
            }

            var emittedOpset = Assert.Single(emittedModel.OpsetImport, static opset => opset.Domain.Length == 0);
            Assert.Equal(testCase.Opset, emittedOpset.Version);
            var emittedNode = Assert.Single(emittedModel.Graph.Nodes);
            Assert.Equal(testCase.OpType == "Cast" ? typeof(Onnxify.Cast) : typeof(OnnxNode), emittedNode.GetType());
            Assert.Equal(typeof(OnnxNode), original.Graph.Nodes.Single().GetType());
            Assert.Equal(testCase.OpType, importedNode.OpType);
            Assert.Equal(original.Graph.Nodes.Single().Name, emittedNode.Name);
            Assert.Equal(original.Graph.Nodes.Single().OpType, emittedNode.OpType);
            Assert.Equal(original.Graph.Nodes.Single().DocString, emittedNode.DocString);
            Assert.Equal(original.Graph.Nodes.Single().Inputs.Select(static edge => edge.Name), emittedNode.Inputs.Select(static edge => edge.Name));
            Assert.Equal(original.Graph.Nodes.Single().Outputs.Select(static edge => edge.Name), emittedNode.Outputs.Select(static edge => edge.Name));
            Assert.Equal(original.Graph.Nodes.Single().Attributes.Select(static attribute => attribute.Name), emittedNode.Attributes.Select(static attribute => attribute.Name));

            foreach (var originalAttribute in original.Graph.Nodes.Single().Attributes)
            {
                var emittedAttribute = Assert.Single(emittedNode.Attributes, attribute => attribute.Name == originalAttribute.Name);
                Assert.True(
                    System.Collections.StructuralComparisons.StructuralEqualityComparer.Equals(
                        originalAttribute.GetValue(),
                        emittedAttribute.GetValue()),
                    $"{testCase.OpType} attribute '{originalAttribute.Name}' changed during opset-{testCase.Opset} round-trip.");
            }
        }
    }

    private static OnnxModel CreateLegacyModel(string opType, int opset)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = opset });
        (long[] InputShape, long[] OutputShape, Type OutputType) shapeInfo = opType switch
        {
            "Squeeze" => (new long[] { 2, 1, 3, 1 }, new long[] { 2, 3 }, typeof(float)),
            "Unsqueeze" => (new long[] { 2, 3 }, new long[] { 1, 2, 1, 3 }, typeof(float)),
            "Shape" => (new long[] { 2, 3 }, new long[] { 2 }, typeof(long)),
            "ReduceSum" => (new long[] { 2, 3 }, new long[] { 2, 1 }, typeof(float)),
            "Reshape" => (new long[] { 2, 3 }, new long[] { 3, 2 }, typeof(float)),
            "Cast" => (new long[] { 2, 3 }, new long[] { 2, 3 }, typeof(long)),
            _ => (new long[] { 2, 3 }, new long[] { 2, 3 }, typeof(float)),
        };

        var input = model.Graph.AddInput("input", CreateTensorType(typeof(float), shapeInfo.InputShape));
        var output = model.Graph.AddOutput("output", CreateTensorType(shapeInfo.OutputType, shapeInfo.OutputShape));
        var inputs = new List<IOnnxGraphEdge> { input };
        var attributes = new List<OnnxAttribute>();

        switch (opType)
        {
            case "Cast":
                attributes.Add(new OnnxAttribute<long>("to", 7L));
                break;
            case "Clip":
                attributes.Add(new OnnxAttribute<float>("min", -1f));
                attributes.Add(new OnnxAttribute<float>("max", 1f));
                break;
            case "Reshape":
                inputs.Add(model.Graph.AddTensor("shape", [2], [3L, 2L]));
                break;
            case "Squeeze":
                attributes.Add(new OnnxAttribute<long[]>("axes", [-3L, -1L]));
                break;
            case "Unsqueeze":
                attributes.Add(new OnnxAttribute<long[]>("axes", [0L, -2L]));
                break;
            case "ReduceSum":
                attributes.Add(new OnnxAttribute<long[]>("axes", [1L]));
                attributes.Add(new OnnxAttribute<long>("keepdims", 1L));
                break;
        }

        model.Graph.AddNode("legacy_node", opType, string.Empty, "legacy-schema", inputs, [output], attributes);
        return model;
    }

    private static Type GetOutputElementType(string opType) => opType is "Cast" or "Shape" ? typeof(long) : typeof(float);

    private static long[] GetInputShape(string opType) => opType switch
    {
        "Squeeze" => [2, 1, 3, 1],
        _ => [2, 3],
    };

    private static T[] RunOnnx<T>(OnnxModel model, float[] inputValues, long[] inputShape)
    {
        var path = Path.Combine(Path.GetTempPath(), $"oxy029-opset-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path);
            using var session = new InferenceSession(path);
            var inputTensor = new DenseTensor<float>(inputValues, inputShape.Select(static dimension => checked((int)dimension)).ToArray());
            var inputs = new[] { NamedOnnxValue.CreateFromTensor("input", inputTensor) };
            using var outputs = session.Run(inputs);
            return outputs.Single().AsTensor<T>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static OnnxTensorType CreateTensorType(Type elementType, long[] dimensions)
    {
        if (elementType == typeof(float))
        {
            return OnnxTensorType.Create<float>(dimensions.Select(static dimension => new OnnxDimension<long>(dimension)));
        }

        return OnnxTensorType.Create<long>(dimensions.Select(static dimension => new OnnxDimension<long>(dimension)));
    }

    private static string FormatDiagnostics(IEnumerable<CompilerDiagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic => diagnostic.Message));
}
