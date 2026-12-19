using Onnxify.Compiler;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Onnxify.Compiler.Tests;

internal static class CompilerTestSource
{
    public static CSharpTorchSharpSource WithFloat32TensorInputs(string sourceText)
    {
        var method = FindMethod(sourceText);
        var inputs = method.ParameterList.Parameters
            .Where(static parameter => parameter.Type?.ToString().EndsWith("Tensor", StringComparison.Ordinal) == true)
            .Select(static parameter => Float32(parameter.Identifier.ValueText))
            .ToArray();
        return WithTensorInputs(sourceText, inputs);
    }

    public static CSharpTorchSharpSource WithTensorInputs(
        string sourceText,
        params (string Name, CompilerElementType ElementType)[] inputs)
    {
        var tensorParameters = FindMethod(sourceText).ParameterList.Parameters
            .Where(static parameter => parameter.Type?.ToString().EndsWith("Tensor", StringComparison.Ordinal) == true)
            .Select(static parameter => parameter.Identifier.ValueText)
            .ToArray();
        if (!tensorParameters.SequenceEqual(inputs.Select(static input => input.Name), StringComparer.Ordinal))
        {
            throw new ArgumentException(
                $"Input dtype contracts [{string.Join(", ", inputs.Select(static input => input.Name))}] must match tensor parameters [{string.Join(", ", tensorParameters)}] in order.",
                nameof(inputs));
        }

        return CreateAttributedSource(sourceText, inputs, []);
    }

    public static CSharpTorchSharpSource WithTensorInputsAndOutputs(
        string sourceText,
        (string Name, CompilerElementType ElementType)[] inputs,
        (string Name, CompilerElementType ElementType)[] outputs)
    {
        return CreateAttributedSource(sourceText, inputs, outputs);
    }

    private static CSharpTorchSharpSource CreateAttributedSource(
        string sourceText,
        IEnumerable<(string Name, CompilerElementType ElementType)> inputs,
        IEnumerable<(string Name, CompilerElementType ElementType)> outputs)
    {
        var attributes = inputs.Select(static input => Attribute("ModuleInput", input))
            .Concat(outputs.Select(static output => Attribute("ModuleOutput", output)));
        var sourceRoot = CSharpSyntaxTree.ParseText("internal sealed class __TestSource { " + sourceText + " }").GetRoot();
        var members = sourceRoot.DescendantNodes().OfType<MethodDeclarationSyntax>().Any()
            ? sourceText
            : "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { " + sourceText + " }";
        return new CSharpTorchSharpSource(
            string.Join(Environment.NewLine, attributes)
            + Environment.NewLine
            + "internal sealed class __TestSource {"
            + Environment.NewLine
            + members
            + Environment.NewLine
            + "}");
    }

    private static string Attribute(string name, (string Name, CompilerElementType ElementType) value)
    {
        return $"[global::Onnxify.TorchSharp.{name}Attribute(\"{value.Name}\", global::TorchSharp.torch.ScalarType.{TorchScalarType(value.ElementType)})]";
    }

    private static string TorchScalarType(CompilerElementType elementType)
    {
        return elementType switch
        {
            CompilerElementType.Boolean => "Bool",
            CompilerElementType.UInt8 => "Byte",
            CompilerElementType.Int8 => "Int8",
            CompilerElementType.Int16 => "Int16",
            CompilerElementType.UInt16 => "UInt16",
            CompilerElementType.Int32 => "Int32",
            CompilerElementType.Int64 => "Int64",
            CompilerElementType.Float16 => "Float16",
            CompilerElementType.BFloat16 => "BFloat16",
            CompilerElementType.Float32 => "Float32",
            CompilerElementType.Float64 => "Float64",
            _ => throw new ArgumentOutOfRangeException(nameof(elementType), elementType, "No TorchSharp ScalarType mapping exists."),
        };
    }

    private static MethodDeclarationSyntax FindMethod(string sourceText)
    {
        var root = CSharpSyntaxTree.ParseText("internal sealed class __TestSource { " + sourceText + " }").GetRoot();
        var method = root.DescendantNodes().OfType<MethodDeclarationSyntax>().FirstOrDefault();
        if (method is null)
        {
            var wrappedRoot = CSharpSyntaxTree.ParseText(
                    "internal sealed class __TestSource { public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { "
                    + sourceText
                    + " } }")
                .GetRoot();
            method = wrappedRoot.DescendantNodes().OfType<MethodDeclarationSyntax>().FirstOrDefault();
        }
        return method ?? throw new ArgumentException("The test source must contain a C# method.", nameof(sourceText));
    }

    public static (string Name, CompilerElementType ElementType) Float32(string name)
    {
        return (name, CompilerElementType.Float32);
    }

    public static (string Name, CompilerElementType ElementType) Boolean(string name)
    {
        return (name, CompilerElementType.Boolean);
    }

    public static (string Name, CompilerElementType ElementType) Float64(string name)
    {
        return (name, CompilerElementType.Float64);
    }

    public static (string Name, CompilerElementType ElementType) Float16(string name)
    {
        return (name, CompilerElementType.Float16);
    }
}
