using Avalonia;

namespace STS2Companion.App;

internal static class Program
{
    public static int PipePort { get; private set; } = 47221;
    public static string? ProtocolOverride { get; private set; }
    public static string? ModelDirOverride { get; private set; }

    [STAThread]
    public static void Main(string[] args)
    {
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--port" && i + 1 < args.Length && int.TryParse(args[++i], out var p))
                PipePort = p;
            else if (args[i] == "--protocol" && i + 1 < args.Length)
                ProtocolOverride = args[++i];
            else if (args[i] == "--model-dir" && i + 1 < args.Length)
                ModelDirOverride = args[++i];
        }

        BuildAvaloniaApp().StartWithClassicDesktopLifetime(args);
    }

    public static AppBuilder BuildAvaloniaApp()
        => AppBuilder.Configure<App>()
            .UsePlatformDetect()
            .WithInterFont()
            .LogToTrace();
}
