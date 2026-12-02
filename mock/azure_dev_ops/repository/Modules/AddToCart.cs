using System;
using Ranorex;
using Ranorex.Core.Testing;

namespace ShopDemo.Tests.Modules
{
    /// <summary>
    /// Adds the selected product to the cart and waits for the cart page.
    /// </summary>
    [TestModule("d82e4b17-0004-4a9c-9e30-1b6f8c2d7e45", ModuleType.UserCode, 1)]
    public class AddToCart : ITestModule
    {
        private static readonly ShopDemoRepository repo = ShopDemoRepository.Instance;

        void ITestModule.Run()
        {
            Mouse.DefaultMoveTime = 300;

            Report.Info("Mouse", "Clicking 'ProductPage.BtnAddToCart'.");
            repo.ProductPage.BtnAddToCart.Click();

            // The cart page renders only after cart-service confirms the item.
            repo.CartPage.SelfInfo.WaitForExists(30000);
        }
    }
}
