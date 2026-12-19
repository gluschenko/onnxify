using Onnxify;
using Onnxify.Compiler;

namespace Onnxify.Compiler.Tests;

internal static class GeneratedModuleTestHelpers
{
    public static IDisposable CreateModule(
        Type moduleType,
        CompilerResult<IFile[]> generated,
        string name,
        OnnxModel? weightsModel = null
    )
    {
        var generatedFiles = generated.Value
            ?? throw new InvalidOperationException("Generated module artifacts are missing.");
        var nameConstructor = moduleType.GetConstructor([typeof(string)]);
        var weightsPathConstructor = moduleType.GetConstructor([typeof(string), typeof(string)]);
        if (weightsPathConstructor is null)
        {
            if (nameConstructor is null)
            {
                throw new InvalidOperationException($"Generated module '{moduleType.FullName}' has no supported constructor.");
            }

            return CreateInstance(nameConstructor, name);
        }

        var artifact = generatedFiles.OfType<BinaryFile>().SingleOrDefault();
        if (artifact is null && weightsModel is null)
        {
            throw new InvalidOperationException(
                "Generated module requires external weights; supply the source ONNX model or a generated binary artifact."
            );
        }

        var path = Path.Combine(
            Path.GetTempPath(),
            $"onnxify-test-{Guid.NewGuid():N}-{artifact?.Name ?? "weights.onnx"}"
        );
        try
        {
            if (artifact is not null)
            {
                File.WriteAllBytes(path, artifact.Data.ToArray());
            }
            else
            {
                var model = weightsModel
                    ?? throw new InvalidOperationException(
                        "The source ONNX model is required when no binary weight artifact is available."
                    );
                model.Save(path, overwrite: true);
            }
            return CreateInstance(weightsPathConstructor, path, name);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static IDisposable CreateInstance(
        System.Reflection.ConstructorInfo constructor,
        params object[] arguments
    )
    {
        var instance = constructor.Invoke(arguments) as IDisposable;
        if (instance is null)
        {
            throw new InvalidOperationException(
                $"Could not create an IDisposable module using constructor '{constructor}'."
            );
        }

        return instance;
    }
}
