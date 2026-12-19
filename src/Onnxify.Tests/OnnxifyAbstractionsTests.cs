using Onnxify.Abstractions.Data.Numerics;
using Onnxify.Abstractions.Helpers;
using Onnxify.Safetensors;

namespace Onnxify.Tests;

public class OnnxifyAbstractionsTests
{
    [Fact]
    public void NumericTypes_UseOnnxifyAbstractionsNamespaces()
    {
        var numericTypes = new[]
        {
            typeof(Complex128),
            typeof(Complex64),
#if !NET5_0_OR_GREATER
            typeof(Float16),
#endif
            typeof(Float4E2M1),
            typeof(Float8E4M3FN),
            typeof(Float8E4M3FNUZ),
            typeof(Float8E5M2),
            typeof(Float8E5M2FNUZ),
            typeof(Float8E8M0),
            typeof(Int2),
            typeof(Int4),
            typeof(UInt2),
            typeof(UInt4),
        };

        Assert.All(
            numericTypes,
            numericType =>
            {
                Assert.Equal("Onnxify.Abstractions", numericType.Assembly.GetName().Name);
                Assert.Equal("Onnxify.Abstractions.Data.Numerics", numericType.Namespace);
            }
        );
        Assert.Equal("Onnxify.Abstractions", typeof(MathHelper).Assembly.GetName().Name);
        Assert.Equal("Onnxify.Abstractions.Helpers", typeof(MathHelper).Namespace);
#if NET11_0_OR_GREATER
        Assert.Equal("System.Numerics", typeof(BFloat16).Namespace);
#else
        Assert.Equal("Onnxify.Abstractions", typeof(BFloat16).Assembly.GetName().Name);
        Assert.Equal("Onnxify.Abstractions.Data.Numerics", typeof(BFloat16).Namespace);
#endif
    }

    [Fact]
    public void SafetensorsAssembly_ReferencesAbstractionsWithoutOnnxify()
    {
        var referencedAssemblyNames = typeof(SafeTensors).Assembly
            .GetReferencedAssemblies()
            .Select(static assemblyName => assemblyName.Name)
            .ToArray();

        Assert.Contains("Onnxify.Abstractions", referencedAssemblyNames);
        Assert.DoesNotContain("Onnxify", referencedAssemblyNames);
    }
}
