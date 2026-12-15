using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Media;
using Avalonia.Threading;
using STS2Companion.Core.Inference;
using STS2Companion.Core.Transport;

namespace STS2Companion.App;

public partial class MainWindow : Window
{
    private OnnxAdvisor? _advisor;
    private SnapshotPipeServer? _server;

    public MainWindow()
    {
        InitializeComponent();
        Opened += OnWindowOpened;
        Closing += OnWindowClosing;
    }

    private void OnWindowOpened(object? sender, EventArgs e)
    {
        Task.Run(() =>
        {
            try
            {
                var (protocolPath, modelDir) = ResolveAssetPaths();
                _advisor = new OnnxAdvisor(protocolPath, modelDir, warmupRuns: 10);
                _server = new SnapshotPipeServer(_advisor, Program.PipePort);
                _server.OnUpdate += upd => Dispatcher.UIThread.Post(() => ApplyUpdate(upd));
                _server.Start();

                Dispatcher.UIThread.Post(() =>
                {
                    ModelInfoText.Text = $"ONNX {_advisor.ActualSha256[..10]} · {_advisor.Protocol.GameVersion} · 127.0.0.1:{Program.PipePort}";
                });
            }
            catch (Exception ex)
            {
                Dispatcher.UIThread.Post(() =>
                {
                    StatusDot.Fill = Brushes.OrangeRed;
                    SubtitleText.Text = "Startup failed";
                    ShowBanner("Model / Protocol Load Error", ex.Message, "#7F1D1D");
                });
            }
        });
    }

    private async void OnWindowClosing(object? sender, WindowClosingEventArgs e)
    {
        if (_server is not null)
        {
            await _server.DisposeAsync();
            _server = null;
        }
        _advisor?.Dispose();
        _advisor = null;
    }

    private void OnTopmostClicked(object? sender, RoutedEventArgs e)
    {
        Topmost = TopmostToggle.IsChecked == true;
    }

    private void OnManualClearClicked(object? sender, RoutedEventArgs e)
    {
        ShowBanner("Advice Cleared", "Manually cleared stale recommendations. Waiting for next decision snapshot.", "#262D3D");
        HudCard.IsVisible = false;
    }

    private void ApplyUpdate(AdvisorUpdate upd)
    {
        SubtitleText.Text = upd.StatusMessage;
        LatencyBadge.Text = upd.EndToEndMs > 0 ? $"{upd.EndToEndMs:F2} ms" : "-- ms";

        switch (upd.UiState)
        {
            case AdvisorUiState.WaitingForGame:
                StatusDot.Fill = SolidColorBrush.Parse("#F59E0B");
                HudCard.IsVisible = false;
                ShowBanner("Waiting for STS2 Mod", upd.StatusMessage, "#262D3D");
                break;

            case AdvisorUiState.ConnectedIdle:
                StatusDot.Fill = SolidColorBrush.Parse("#34D399");
                HudCard.IsVisible = false;
                ShowBanner("Connected (Read-Only)", "Mod connected. Recommendations appear automatically at stable combat decision points.", "#1E3A2F");
                break;

            case AdvisorUiState.ClearedStale:
                StatusDot.Fill = SolidColorBrush.Parse("#38BDF8");
                ShowBanner("Stale Advice Cleared", upd.StatusMessage, "#1E3A5F");
                break;

            case AdvisorUiState.CombatEnded:
                StatusDot.Fill = SolidColorBrush.Parse("#34D399");
                HudCard.IsVisible = false;
                ShowBanner("Combat Finished", upd.StatusMessage, "#1E3A2F");
                break;

            case AdvisorUiState.PausedUnsupported:
                StatusDot.Fill = SolidColorBrush.Parse("#EF4444");
                ShowBanner("Advice Paused (Safety Guard)", upd.StatusMessage, "#7F1D1D");
                break;

            case AdvisorUiState.ActiveAdvice when upd.Advice is not null:
                StatusDot.Fill = SolidColorBrush.Parse("#34D399");
                RenderAdvice(upd.Advice);
                break;
        }
    }

    private void RenderAdvice(AdviceResult adv)
    {
        StateBanner.IsVisible = false;
        AdvicePanel.IsVisible = true;
        HudCard.IsVisible = true;

        EncounterText.Text = adv.Encounter;
        RoomText.Text = adv.Room;
        SnapRoundText.Text = $"R{adv.Round} · #{adv.SnapshotId}";
        HpText.Text = $"HP {adv.PlayerHp}/{adv.PlayerMaxHp}";
        BlockText.Text = $"Block {adv.PlayerBlock}";
        EnergyText.Text = $"Energy {adv.Energy}/{adv.MaxEnergy}";
        NearTieBadge.IsVisible = adv.IsNearTie;

        BindSlot(0, adv.Top3, Rec1Card, Rec1Label, Rec1Pct, Rec1Target, Rec1Bar);
        BindSlot(1, adv.Top3, Rec2Card, Rec2Label, Rec2Pct, Rec2Target, Rec2Bar);
        BindSlot(2, adv.Top3, Rec3Card, Rec3Label, Rec3Pct, Rec3Target, Rec3Bar);
    }

    private static void BindSlot(
        int idx,
        IReadOnlyList<ActionRecommendation> top3,
        Border card,
        TextBlock label,
        TextBlock pct,
        TextBlock target,
        ProgressBar bar)
    {
        if (idx >= top3.Count)
        {
            card.IsVisible = false;
            return;
        }
        var rec = top3[idx];
        card.IsVisible = true;
        label.Text = rec.Label;
        double percent = Math.Clamp(rec.Preference * 100.0, 0.0, 100.0);
        pct.Text = $"{percent:F1}%";
        bar.Value = percent;
        if (!string.IsNullOrEmpty(rec.TargetLabel))
        {
            target.Text = $"Target: {rec.TargetLabel}";
            target.IsVisible = true;
        }
        else
        {
            target.IsVisible = false;
        }
    }

    private void ShowBanner(string title, string detail, string borderHex)
    {
        AdvicePanel.IsVisible = false;
        StateBanner.IsVisible = true;
        StateBanner.BorderBrush = SolidColorBrush.Parse(borderHex);
        BannerTitle.Text = title;
        BannerDetail.Text = detail;
    }

    private static (string protocolPath, string modelDir) ResolveAssetPaths()
    {
        if (!string.IsNullOrEmpty(Program.ProtocolOverride) && !string.IsNullOrEmpty(Program.ModelDirOverride))
            return (Program.ProtocolOverride, Program.ModelDirOverride);

        // 1. Standalone published bundle layout: <AppBase>/assets/
        string appAssets = Path.Combine(AppContext.BaseDirectory, "assets");
        string bundledProto = Path.Combine(appAssets, "stage2_protocol.json");
        string bundledModel = Path.Combine(appAssets, "model_package");
        if (File.Exists(bundledProto) && Directory.Exists(bundledModel))
            return (bundledProto, bundledModel);

        // 2. Developer repo walk-up layout
        var dir = new DirectoryInfo(Directory.GetCurrentDirectory());
        while (dir is not null)
        {
            string p = Path.Combine(dir.FullName, "contracts", "stage2_protocol.json");
            string m = Path.Combine(dir.FullName, "experiments", "stage2_model_package");
            if (File.Exists(p) && Directory.Exists(m))
                return (p, m);
            dir = dir.Parent;
        }

        throw new FileNotFoundException(
            "Could not locate stage2_protocol.json and model_package in ./assets/ or repository root.");
    }
}
