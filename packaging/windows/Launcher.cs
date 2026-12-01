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
            // A project path cannot contain a double quote on Windows.
            if (args.Length != 0 && (args.Length != 2 || args[0] != "--project" ||
                !File.Exists(args[1]))) {
                throw new ArgumentException("Use --project followed by an existing project file.");
            }
            string command = "-I -B \"" + Path.Combine(root, "launch.py") + "\"";
            if (args.Length == 2)
                command += " --project \"" + Path.GetFullPath(args[1]) + "\"";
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
