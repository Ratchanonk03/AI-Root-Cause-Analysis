using System;
using Ranorex;
using Ranorex.Core.Testing;

namespace ShopDemo.Tests.Modules
{
    /// <summary>
    /// Submits the login form by clicking the sign-in button.
    /// </summary>
    [TestModule("c41d7a90-0003-4b2e-8f61-7a2d9e0b5c34", ModuleType.UserCode, 1)]
    public class ClickSignIn : ITestModule
    {
        private static readonly ShopDemoRepository repo = ShopDemoRepository.Instance;

        void ITestModule.Run()
        {
            Mouse.DefaultMoveTime = 300;

            Report.Info("Mouse", "Clicking 'LoginPage.BtnSignIn'.");
            repo.LoginPage.BtnSignIn.Click();

            repo.AccountPage.SelfInfo.WaitForExists(10000);
        }
    }
}
