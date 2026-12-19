using Godot;
using MegaCrit.Sts2.Core.Nodes.Screens.Timeline;
using MegaCrit.Sts2.Core.Nodes.Screens.Timeline.UnlockScreens;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Timeline;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Screens.CharacterSelect;
using MegaCrit.Sts2.Core.Nodes.Screens.MainMenu;
using MegaCrit.Sts2.Core.Runs;

namespace SpireCoach;

// One launch attempt is bound to a new session. Never touch Abandon, multiplayer,
// profile selection, daily/custom modes, or a confirmation outside character select.
internal sealed class StartRun
{
    public string Id { get; } = Guid.NewGuid().ToString("N");
    public bool Loading { get; private set; }

    private bool mandatoryTimeline;

    public object Read(List<Func<bool>> moves)
    {
        var menu = NGame.Instance?.MainMenu;
        if (Loading) return new { status = "busy" };
        if (menu == null || menu.SubmenuStack == null) return new { status = "idle" };
        if (NModalContainer.Instance?.OpenModal != null || menu.PatchNotesScreen?.IsOpen == true)
            return new { status = "manual", screen = "MenuOverlay" };

        object Offer(Control? button, string type, Action? callback = null)
        {
            if (button == null || !button.IsVisibleInTree() || button.IsQueuedForDeletion() ||
                button is NClickableControl { IsEnabled:false }) return new {status = "busy"};
            moves.Add(() => {
                GD.Print($"[SpireCoach] menu {type}");
                if (type is "embark" or "resume") Loading = true;
                if (callback != null) callback();
                else ((NClickableControl)button).ForceClick();
                return true;
            });
            return new {status=type.StartsWith("timeline_") ? "manual" : "run", screen="StartRun", act=0, floor=0, hp=0, max_hp=0, gold=0,
                deck=Array.Empty<string>(), actions=new[]{new {type, kind=type, label=type, cost=0,
                    id=button.GetInstanceId().ToString()}}};
        }

        var sub = menu.SubmenuStack.Peek();
        if (sub == null)
        {
            var resume = menu.GetNodeOrNull<NMainMenuTextButton>("MainMenuTextButtons/ContinueButton");
            if (resume?.Visible == true) return Offer(resume, "resume");
            var play = menu.GetNodeOrNull<NMainMenuTextButton>("MainMenuTextButtons/SingleplayerButton");
            if (play is {IsEnabled:false} && !SaveManager.Instance.HasRunSave &&
                SaveManager.Instance.GetDiscoveredEpochCount() > 0)
            {
                var timeline = menu.GetNodeOrNull<NMainMenuTextButton>("MainMenuTextButtons/TimelineButton");
                return Offer(timeline, "timeline_open", () => {
                    mandatoryTimeline = true;
                    timeline!.ForceClick();
                });
            }
            if (play is {IsEnabled:true}) mandatoryTimeline = false;
            return Offer(play, "solo");
        }
        // Only follow a forced unlock that this launch opened. Never browse completed chapters.
        if (mandatoryTimeline && sub is NTimelineScreen page)
        {
            var holder = page.GetNodeOrNull<Control>("%UnlockScreenHolder");
            var unlock = holder?.GetChildren().OfType<NUnlockScreen>().FirstOrDefault(n => n.IsVisibleInTree());
            if (unlock != null)
                return Offer(unlock.GetNodeOrNull<NClickableControl>("ConfirmButton"), "timeline_confirm");
            var inspect = page.GetNodeOrNull<NEpochInspectScreen>("%EpochInspectScreen");
            if (inspect?.IsVisibleInTree() == true)
                return Offer(inspect.GetNodeOrNull<NClickableControl>("%CloseButton"), "timeline_continue");
            var slot = page.FindChildren("*", "", true, false).OfType<NEpochSlot>()
                .FirstOrDefault(n => n.State == EpochSlotState.Obtained && n.IsVisibleInTree() && n.IsEnabled);
            if (slot != null) return Offer(slot, "timeline_reveal");
            if (SaveManager.Instance.GetDiscoveredEpochCount() == 0 && !page.IsScreenQueued())
                return Offer(page.GetNodeOrNull<NClickableControl>("BackButton"), "timeline_back");
            return new {status="busy"};
        }
        if (sub is NSingleplayerSubmenu solo)
            return Offer(solo.GetNodeOrNull<NClickableControl>("StandardButton"), "standard");
        if (sub is NCharacterSelectScreen screen && screen.Lobby is {} lobby &&
            lobby.NetService.Type == NetGameType.Singleplayer && lobby.GameMode == GameMode.Standard)
        {
            var ironclad = screen.GetNodeOrNull<Control>("CharSelectButtons/ButtonContainer")?.GetChildren()
                .OfType<NCharacterSelectButton>().FirstOrDefault(b => !b.IsRandom && !b.IsLocked &&
                    b.Character?.GetType().Name == "Ironclad");
            if (ironclad == null) return new {status="busy"};
            if (!ironclad.IsSelected) return Offer(ironclad, "ironclad", ironclad.Select);
            if (lobby.Ascension != 0) return Offer(ironclad, "a0", () => lobby.SyncAscensionChange(0));
            return Offer(screen.GetNodeOrNull<NConfirmButton>("ConfirmButton"), "embark");
        }
        return new {status="manual", screen=sub.GetType().Name};
    }
}
