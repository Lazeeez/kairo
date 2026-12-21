using Kairo.Daemon;
using Kairo.Inference;

var builder = Host.CreateApplicationBuilder(args);

builder.Services.AddWindowsService(options =>
{
    options.ServiceName = "Kairo.AI.Daemon";
});

builder.Services.AddSingleton(_ => new KairoPipeline());
builder.Services.AddHostedService<KairoPipeServer>();

var host = builder.Build();
host.Run();
