// Read unrelated RAW scans concurrently. The Python caller still adds each
// spectrum in its original order using the version 3 strict C accumulator.
using System;
using System.Threading.Tasks;
using ThermoFisher.CommonCore.Data.Interfaces;
using ThermoFisher.CommonCore.Data.Business;
using ThermoFisher.CommonCore.RawFileReader;

namespace SCMeTALocal.V4
{
    public sealed class ProfileBatch : IDisposable
    {
        private readonly IRawDataPlus[] files;
        private readonly int[] scans;
        public double[][] Mass;
        public double[][] Height;
        public ProfileBatch(string path, int[] numbers, int n)
        {
            scans = numbers;
            files = new IRawDataPlus[n];
            try {
                Parallel.For(0,n, t => {
                    var reader = RawFileReaderAdapter.FileFactory(path);
                    files[t] = reader;
                    if(!reader.IsOpen || reader.IsError || reader.InAcquisition)
                        throw new InvalidOperationException("Unavailable or acquiring RAW");
                    reader.SelectInstrument(Device.MS,1);
                });
            } catch { Dispose(); throw; }
        }
        public void Read(int start, int count)
        {
            var mz = new double[count][];
            var height = new double[count][];
            Parallel.For(0,files.Length,t => {
                var file = files[t];
                for(int index=t*count/files.Length;index<(t+1)*count/files.Length;index++) {
                    int scan = scans[start+index];
                    var stats=file.GetScanStatsForScanNumber(scan);
                    double[] x, y;
                    if(stats.IsCentroidScan && stats.SpectrumPacketType.ToString()=="FtCentroid") {
                        var stream = file.GetCentroidStream(scan,false);
                        x=stream.Masses;
                        y=stream.Intensities;
                    } else {
                        var stream=file.GetSegmentedScanFromScanNumber(scan,stats);
                        x=stream.Positions;
                        y=stream.Intensities;
                    }
                    if(x==null || y==null || x.Length!=y.Length || x.Length<2)
                        throw new InvalidOperationException("Incomplete scan");
                    // MSSpectrum stores heights as float32 before interpolation.
                    var rounded=new double[y.Length];
                    for(int j=0;j<y.Length;++j) rounded[j]=(double)(float)y[j];
                    mz[index]=x;
                    height[index]=rounded;
                }
            });
            Mass=mz;
            Height=height;
        }
        public void Dispose()
        {
            foreach(var file in files) if(file!=null) file.Dispose();
            Mass=null;
            Height=null;
        }
    }
}
