using System.Windows;
using System.Windows.Controls;
using Kairo.Core;

namespace Kairo.App;

public partial class SlashCommandStudioWindow : Window
{
    private readonly SlashCommandRegistry _registry;

    public SlashCommandStudioWindow(SlashCommandRegistry registry)
    {
        InitializeComponent();
        WindowThemeHelper.ApplyDarkWindowChrome(this);
        _registry = registry;
        ReloadList();
    }

    private void ReloadList(string? selectTrigger = null)
    {
        CommandsList.ItemsSource = null;
        CommandsList.ItemsSource = _registry.AllCommands;
        if (!string.IsNullOrEmpty(selectTrigger))
        {
            var found = _registry.AllCommands.FirstOrDefault(c => c.Trigger.Equals(selectTrigger, StringComparison.OrdinalIgnoreCase));
            if (found != null) CommandsList.SelectedItem = found;
        }
        else if (CommandsList.Items.Count > 0)
        {
            CommandsList.SelectedIndex = 0;
        }
    }

    private void CommandsList_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (CommandsList.SelectedItem is not SlashCommand cmd) return;
        TriggerBox.Text = cmd.Trigger;
        TitleBox.Text = cmd.Title;
        DescBox.Text = cmd.Description;
        SystemPromptBox.Text = cmd.SystemPrompt;
        for (int i = 0; i < TierBox.Items.Count; i++)
        {
            if (TierBox.Items[i] is ComboBoxItem item &&
                string.Equals(item.Content?.ToString(), cmd.PreferredTier, StringComparison.OrdinalIgnoreCase))
            {
                TierBox.SelectedIndex = i;
                break;
            }
        }
    }

    private void NewCommand_Click(object sender, RoutedEventArgs e)
    {
        CommandsList.SelectedIndex = -1;
        TriggerBox.Text = "/custom";
        TitleBox.Text = "My Custom Command";
        DescBox.Text = "Short description shown in autocomplete";
        SystemPromptBox.Text = "You are a concise expert assistant. Follow these instructions:";
        TierBox.SelectedIndex = 0;
        TriggerBox.Focus();
        StatusLabel.Text = "Creating new slash command — click Save Command when ready.";
    }

    private void SaveCommand_Click(object sender, RoutedEventArgs e)
    {
        string trigger = TriggerBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(trigger))
        {
            StatusLabel.Text = "Trigger cannot be empty (e.g. /arch).";
            return;
        }
        if (!trigger.StartsWith('/')) trigger = "/" + trigger;
        string tier = (TierBox.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "Auto";

        var cmd = new SlashCommand(
            trigger.ToLowerInvariant(),
            string.IsNullOrWhiteSpace(TitleBox.Text) ? trigger : TitleBox.Text.Trim(),
            DescBox.Text.Trim(),
            SystemPromptBox.Text.Trim(),
            tier);

        _registry.AddOrUpdate(cmd);
        ReloadList(cmd.Trigger);
        StatusLabel.Text = $"Saved '{cmd.Trigger}' ({tier} tier) — immediately active in Kairo bar.";
    }

    private void DeleteCommand_Click(object sender, RoutedEventArgs e)
    {
        string trigger = TriggerBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(trigger)) return;
        if (_registry.Remove(trigger))
        {
            ReloadList();
            StatusLabel.Text = $"Deleted '{trigger}'.";
        }
    }

    private void ResetDefaults_Click(object sender, RoutedEventArgs e)
    {
        _registry.ResetDefaults();
        ReloadList();
        StatusLabel.Text = "Restored all 10 built-in slash commands.";
    }
}
