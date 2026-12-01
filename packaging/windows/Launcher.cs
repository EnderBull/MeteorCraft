using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

internal static class Launcher {
    [STAThread]
    static int Main(string[] args) {
        try {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            string project = null;
            if (args.Length == 1)
                project = args[0];
            else if (args.Length == 2 && args[0] == "--project")
                project = args[1];
            else if (args.Length != 0)
                throw new ArgumentException("Use MeteorCraft.exe [--project] <project.mcproj>.");
            if (project != null && !File.Exists(project))
                throw new FileNotFoundException("Project file does not exist: " + project);
            string command = "-I -B \"" + Path.Combine(root, "launch.py") + "\"";
            if (project != null)
                command += " --project \"" + Path.GetFullPath(project) + "\"";
            var info = new ProcessStartInfo(Path.Combine(root, @"runtime\python.exe"), command);
            info.UseShellExecute = false;
            info.CreateNoWindow = true;
            info.WorkingDirectory = root;
            using (var app = Process.Start(info)) {
                app.WaitForExit();
                if (app.ExitCode != 0)
                    throw new InvalidOperationException("MeteorCraft exited with code " + app.ExitCode);
            }
            return 0;
        } catch (Exception error) {
            var assembly = typeof(Launcher).Assembly;
            var version = assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>();
            string title = "MeteorCraft " + (version == null
                ? assembly.GetName().Version.ToString()
                : version.InformationalVersion);
            MessageBox.Show(error.Message, title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
